//! O(1) amortized incremental streaming detokenizer with UTF-8 `\u{FFFD}` lookback,
//! special-token spacing/cleanup, and stop-string suffix-prefix holdback (#196, #199, #203-#206).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum StopReason {
    StopString(String),
    StopTokenId(u32),
}

#[derive(Debug, Clone)]
pub struct DetokenizerConfig {
    pub skip_special_tokens: bool,
    pub spaces_between_special_tokens: bool,
    pub clean_up_tokenization_spaces: bool,
    pub stop_strings: Vec<String>,
    pub include_stop_str_in_output: bool,
}

impl Default for DetokenizerConfig {
    fn default() -> Self {
        Self {
            skip_special_tokens: true,
            spaces_between_special_tokens: true,
            clean_up_tokenization_spaces: false,
            stop_strings: Vec::new(),
            include_stop_str_in_output: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DetokenizeStep {
    pub text: String,
    pub stop_match: Option<String>,
}

pub trait TokenDecoder {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String>;
    fn id_to_token_str(&self, id: u32) -> Option<String>;
    fn is_special_token_id(&self, id: u32) -> bool;
}

#[cfg(feature = "native")]
impl TokenDecoder for tokenizers::Tokenizer {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        self.decode(ids, skip_special_tokens)
            .map_err(|e| e.to_string())
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        self.id_to_token(id)
    }

    fn is_special_token_id(&self, id: u32) -> bool {
        if let Some(tok) = self.id_to_token(id) {
            self.get_added_vocabulary().is_special_token(&tok)
        } else {
            false
        }
    }
}

#[cfg(feature = "native")]
pub type NativeIncrementalDetokenizer<'a> = FastIncrementalDetokenizer<&'a tokenizers::Tokenizer>;

impl<T: TokenDecoder + ?Sized> TokenDecoder for &T {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        (*self).decode_ids(ids, skip_special_tokens)
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        (*self).id_to_token_str(id)
    }

    fn is_special_token_id(&self, id: u32) -> bool {
        (*self).is_special_token_id(id)
    }
}

impl<T: TokenDecoder> TokenDecoder for std::sync::Arc<T> {
    fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
        (**self).decode_ids(ids, skip_special_tokens)
    }

    fn id_to_token_str(&self, id: u32) -> Option<String> {
        (**self).id_to_token_str(id)
    }

    fn is_special_token_id(&self, id: u32) -> bool {
        (**self).is_special_token_id(id)
    }
}

// ============================================================================
// Stage 2: StopStringMatcher (#196, #199)
// ============================================================================

#[derive(Debug, Clone)]
pub struct StopStringMatcher {
    stop_strings: Vec<String>,
    include_stop_str_in_output: bool,
    buffer: String,
    stopped: bool,
    matched: Option<String>,
}

impl StopStringMatcher {
    pub fn new(stop_strings: Vec<String>, include_stop_str_in_output: bool) -> Self {
        let filtered: Vec<String> = stop_strings
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        Self {
            stop_strings: filtered,
            include_stop_str_in_output,
            buffer: String::new(),
            stopped: false,
            matched: None,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn matched_stop(&self) -> Option<&str> {
        self.matched.as_deref()
    }

    pub fn push_str(&mut self, delta: &str) -> DetokenizeStep {
        if self.stopped {
            return DetokenizeStep {
                text: String::new(),
                stop_match: self.matched.clone(),
            };
        }
        if !delta.is_empty() {
            self.buffer.push_str(delta);
        }
        if self.stop_strings.is_empty() {
            let text = std::mem::take(&mut self.buffer);
            return DetokenizeStep {
                text,
                stop_match: None,
            };
        }

        // Find earliest occurrence across all stop strings; tie-break by longest stop string.
        let mut best: Option<(usize, &str)> = None;
        for s in &self.stop_strings {
            if let Some(pos) = self.buffer.find(s.as_str()) {
                match best {
                    None => best = Some((pos, s.as_str())),
                    Some((bpos, bs)) => {
                        if pos < bpos || (pos == bpos && s.len() > bs.len()) {
                            best = Some((pos, s.as_str()));
                        }
                    }
                }
            }
        }

        if let Some((pos, stop_s)) = best {
            let cut = if self.include_stop_str_in_output {
                pos + stop_s.len()
            } else {
                pos
            };
            let stop_owned = stop_s.to_string();
            let text = self.buffer[..cut].to_string();
            self.buffer.clear();
            self.stopped = true;
            self.matched = Some(stop_owned.clone());
            return DetokenizeStep {
                text,
                stop_match: Some(stop_owned),
            };
        }

        // Hold back longest suffix of `self.buffer` that is a proper prefix of any stop string.
        let mut holdback = 0usize;
        for s in &self.stop_strings {
            let max_k = self.buffer.len().min(s.len().saturating_sub(1));
            for k in (1..=max_k).rev() {
                if s.is_char_boundary(k)
                    && self.buffer.is_char_boundary(self.buffer.len() - k)
                    && self.buffer.ends_with(&s[..k])
                {
                    holdback = holdback.max(k);
                    break;
                }
            }
        }

        let emit_len = self.buffer.len() - holdback;
        let text = if emit_len > 0 {
            let out = self.buffer[..emit_len].to_string();
            self.buffer.drain(..emit_len);
            out
        } else {
            String::new()
        };

        DetokenizeStep {
            text,
            stop_match: None,
        }
    }

    pub fn finish(&mut self) -> DetokenizeStep {
        if self.stopped {
            return DetokenizeStep {
                text: String::new(),
                stop_match: self.matched.clone(),
            };
        }
        DetokenizeStep {
            text: std::mem::take(&mut self.buffer),
            stop_match: None,
        }
    }
}

// ============================================================================
// Streaming Tokenization Space Cleanup (#205)
// ============================================================================

const CLEANUP_PATTERNS: &[(&str, &str)] = &[
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
    (" 'll", "'ll"),
    (" 'd", "'d"),
];

#[derive(Debug, Clone, Default)]
struct CleanupSpaceBuffer {
    buf: String,
}

impl CleanupSpaceBuffer {
    fn apply_replacements(s: &str) -> String {
        let mut cur = s.to_string();
        for &(from, to) in CLEANUP_PATTERNS {
            if cur.contains(from) {
                cur = cur.replace(from, to);
            }
        }
        cur
    }

    fn push(&mut self, delta: &str) -> String {
        if delta.is_empty() {
            return String::new();
        }
        self.buf.push_str(delta);
        self.buf = Self::apply_replacements(&self.buf);

        let mut hold = 0usize;
        for &(pat, _) in CLEANUP_PATTERNS {
            let max_k = self.buf.len().min(pat.len().saturating_sub(1));
            for k in (1..=max_k).rev() {
                if pat.is_char_boundary(k)
                    && self.buf.is_char_boundary(self.buf.len() - k)
                    && self.buf.ends_with(&pat[..k])
                {
                    hold = hold.max(k);
                    break;
                }
            }
        }
        let emit_len = self.buf.len() - hold;
        if emit_len > 0 {
            let out = self.buf[..emit_len].to_string();
            self.buf.drain(..emit_len);
            out
        } else {
            String::new()
        }
    }

    fn finish(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let out = Self::apply_replacements(&self.buf);
        self.buf.clear();
        out
    }
}

// ============================================================================
// Stage 1 + 2: FastIncrementalDetokenizer (#203, #204, #205, #206)
// ============================================================================

const MAX_WINDOW: usize = 16;
const KEEP_WINDOW: usize = 8;

pub struct FastIncrementalDetokenizer<D: TokenDecoder> {
    decoder: D,
    cfg: DetokenizerConfig,
    window_ids: Vec<u32>,
    prev_text: String,
    cleanup: CleanupSpaceBuffer,
    stop_matcher: StopStringMatcher,
}

impl<D: TokenDecoder> FastIncrementalDetokenizer<D> {
    pub fn new(decoder: D, cfg: DetokenizerConfig) -> Self {
        let stop_matcher = StopStringMatcher::new(
            cfg.stop_strings.clone(),
            cfg.include_stop_str_in_output,
        );
        Self {
            decoder,
            cfg,
            window_ids: Vec::with_capacity(MAX_WINDOW + 2),
            prev_text: String::new(),
            cleanup: CleanupSpaceBuffer::default(),
            stop_matcher,
        }
    }

    pub fn is_stopped(&self) -> bool {
        self.stop_matcher.is_stopped()
    }

    pub fn stop_reason(&self) -> Option<StopReason> {
        self.stop_matcher
            .matched_stop()
            .map(|s| StopReason::StopString(s.to_string()))
    }

    fn decode_slice(&self, ids: &[u32]) -> Result<String, String> {
        if ids.is_empty() {
            return Ok(String::new());
        }
        if self.cfg.skip_special_tokens {
            return self.decoder.decode_ids(ids, true);
        }
        if !self.cfg.spaces_between_special_tokens {
            return self.decoder.decode_ids(ids, false);
        }

        // `!skip_special_tokens && spaces_between_special_tokens`:
        // Split into maximal non-special runs and individual special tokens,
        // joining non-empty rendered pieces with a single space (`PreTrainedTokenizerBase` behavior).
        let mut pieces: Vec<String> = Vec::new();
        let mut run_start = 0usize;
        for (idx, &id) in ids.iter().enumerate() {
            if self.decoder.is_special_token_id(id) {
                if idx > run_start {
                    let seg = self.decoder.decode_ids(&ids[run_start..idx], false)?;
                    if !seg.is_empty() {
                        pieces.push(seg);
                    }
                }
                let sp = self
                    .decoder
                    .id_to_token_str(id)
                    .unwrap_or_else(|| self.decoder.decode_ids(&[id], false).unwrap_or_default());
                if !sp.is_empty() {
                    pieces.push(sp);
                }
                run_start = idx + 1;
            }
        }
        if run_start < ids.len() {
            let seg = self.decoder.decode_ids(&ids[run_start..], false)?;
            if !seg.is_empty() {
                pieces.push(seg);
            }
        }
        Ok(pieces.join(" "))
    }

    pub fn push_token(&mut self, token_id: u32) -> Result<DetokenizeStep, String> {
        if self.stop_matcher.is_stopped() {
            return Ok(DetokenizeStep {
                text: String::new(),
                stop_match: self.stop_matcher.matched_stop().map(ToString::to_string),
            });
        }

        self.window_ids.push(token_id);
        let curr = self.decode_slice(&self.window_ids)?;

        // #206: Hold back trailing `\u{FFFD}` sequences until subsequent bytes resolve them,
        // including when trailing special tokens follow an incomplete non-special UTF-8 byte sequence.
        let mut non_special_end = self.window_ids.len();
        if !self.cfg.skip_special_tokens {
            while non_special_end > 0
                && self.decoder.is_special_token_id(self.window_ids[non_special_end - 1])
            {
                non_special_end -= 1;
            }
        }
        let (holding_back_fffd, safe_curr): (bool, String) =
            if non_special_end == self.window_ids.len() {
                let ends_fffd = curr.ends_with('\u{FFFD}');
                (ends_fffd, curr.trim_end_matches('\u{FFFD}').to_string())
            } else if non_special_end == 0 {
                (false, curr)
            } else {
                let prefix_str = self.decode_slice(&self.window_ids[..non_special_end])?;
                if prefix_str.ends_with('\u{FFFD}') {
                    (true, prefix_str.trim_end_matches('\u{FFFD}').to_string())
                } else {
                    (false, curr)
                }
            };

        let raw_delta = if safe_curr.starts_with(&self.prev_text) {
            let d = safe_curr[self.prev_text.len()..].to_string();
            self.prev_text.clear();
            self.prev_text.push_str(&safe_curr);
            d
        } else {
            // Fallback common-prefix guard if decoder strips/normalizes boundary chars
            let common = common_char_prefix_len(&self.prev_text, &safe_curr);
            let d = safe_curr[common..].to_string();
            self.prev_text.clear();
            self.prev_text.push_str(&safe_curr);
            d
        };

        // #203: Keep bounded window <= MAX_WINDOW for O(1) amortized decoding.
        // Never drain while holding back a trailing incomplete UTF-8 `\u{FFFD}`.
        if !holding_back_fffd && self.window_ids.len() > MAX_WINDOW {
            let drain_count = self.window_ids.len() - KEEP_WINDOW;
            self.window_ids.drain(..drain_count);
            self.prev_text = self.decode_slice(&self.window_ids)?;
        }

        let cleaned = if self.cfg.clean_up_tokenization_spaces {
            self.cleanup.push(&raw_delta)
        } else {
            raw_delta
        };

        Ok(self.stop_matcher.push_str(&cleaned))
    }

    pub fn finish(&mut self) -> Result<DetokenizeStep, String> {
        if self.stop_matcher.is_stopped() {
            return Ok(DetokenizeStep {
                text: String::new(),
                stop_match: self.stop_matcher.matched_stop().map(ToString::to_string),
            });
        }

        let curr = self.decode_slice(&self.window_ids)?;
        let tail_raw = if curr.starts_with(&self.prev_text) {
            let d = curr[self.prev_text.len()..].to_string();
            self.prev_text = curr;
            d
        } else {
            let common = common_char_prefix_len(&self.prev_text, &curr);
            let d = curr[common..].to_string();
            self.prev_text = curr;
            d
        };

        let cleaned = if self.cfg.clean_up_tokenization_spaces {
            let mut s = self.cleanup.push(&tail_raw);
            s.push_str(&self.cleanup.finish());
            s
        } else {
            tail_raw
        };

        let mut step = self.stop_matcher.push_str(&cleaned);
        if !self.stop_matcher.is_stopped() {
            let end_step = self.stop_matcher.finish();
            step.text.push_str(&end_step.text);
            if step.stop_match.is_none() {
                step.stop_match = end_step.stop_match;
            }
        }
        Ok(step)
    }

    /// Convenience helper for batch decoding a full slice with the same config.
    pub fn decode_full(&self, ids: &[u32]) -> Result<String, String> {
        let mut s = self.decode_slice(ids)?;
        if self.cfg.clean_up_tokenization_spaces {
            s = CleanupSpaceBuffer::apply_replacements(&s);
        }
        Ok(s)
    }
}

fn common_char_prefix_len(a: &str, b: &str) -> usize {
    let mut len = 0usize;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        len += ca.len_utf8();
    }
    len
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    struct BytePieceMockDecoder {
        vocab: HashMap<u32, Vec<u8>>,
        specials: HashSet<u32>,
    }

    impl BytePieceMockDecoder {
        fn new() -> Self {
            Self {
                vocab: HashMap::new(),
                specials: HashSet::new(),
            }
        }

        fn insert_bytes(&mut self, id: u32, bytes: &[u8], special: bool) {
            self.vocab.insert(id, bytes.to_vec());
            if special {
                self.specials.insert(id);
            }
        }
    }

    impl TokenDecoder for BytePieceMockDecoder {
        fn decode_ids(&self, ids: &[u32], skip_special_tokens: bool) -> Result<String, String> {
            let mut raw = Vec::new();
            for &id in ids {
                if skip_special_tokens && self.specials.contains(&id) {
                    continue;
                }
                if let Some(b) = self.vocab.get(&id) {
                    raw.extend_from_slice(b);
                }
            }
            Ok(String::from_utf8_lossy(&raw).into_owned())
        }

        fn id_to_token_str(&self, id: u32) -> Option<String> {
            self.vocab
                .get(&id)
                .map(|b| String::from_utf8_lossy(b).into_owned())
        }

        fn is_special_token_id(&self, id: u32) -> bool {
            self.specials.contains(&id)
        }
    }

    #[test]
    fn test_o1_sliding_window_2000_tokens_matches_full_decode() {
        let mut dec = BytePieceMockDecoder::new();
        let pieces: &[&str] = &["hello", " ", "world", "!", " rust", " ", "fast", "\n"];
        for (i, p) in pieces.iter().enumerate() {
            dec.insert_bytes(i as u32, p.as_bytes(), false);
        }

        let ids: Vec<u32> = (0..2048).map(|i| (i % pieces.len()) as u32).collect();
        let mut detok = FastIncrementalDetokenizer::new(&dec, DetokenizerConfig::default());

        let mut streamed = String::new();
        for &id in &ids {
            let step = detok.push_token(id).unwrap();
            streamed.push_str(&step.text);
        }
        streamed.push_str(&detok.finish().unwrap().text);

        let full = detok.decode_full(&ids).unwrap();
        assert_eq!(streamed, full);
        assert_eq!(streamed.len(), 5888);
    }

    #[test]
    fn test_split_utf8_emoji_and_cjk_fffd_lookback() {
        let mut dec = BytePieceMockDecoder::new();
        let crab = "🦀".as_bytes(); // 4 bytes: F0 9F A6 80
        let cjk = "叫".as_bytes(); // 3 bytes: E5 8F AB
        dec.insert_bytes(1, b"hi ", false);
        dec.insert_bytes(2, &crab[..2], false);
        dec.insert_bytes(3, &crab[2..], false);
        dec.insert_bytes(4, &cjk[..1], false);
        dec.insert_bytes(5, &cjk[1..], false);
        dec.insert_bytes(6, b"!", false);

        let mut detok = FastIncrementalDetokenizer::new(&dec, DetokenizerConfig::default());

        let s1 = detok.push_token(1).unwrap();
        assert_eq!(s1.text, "hi ");

        // Split 4-byte emoji: must NOT emit U+FFFD mid-stream
        let s2 = detok.push_token(2).unwrap();
        assert_eq!(s2.text, "");
        assert!(!s2.text.contains('\u{FFFD}'));

        let s3 = detok.push_token(3).unwrap();
        assert_eq!(s3.text, "🦀");

        // Split 3-byte CJK
        let s4 = detok.push_token(4).unwrap();
        assert_eq!(s4.text, "");
        let s5 = detok.push_token(5).unwrap();
        assert_eq!(s5.text, "叫");

        let s6 = detok.push_token(6).unwrap();
        assert_eq!(s6.text, "!");
        let fin = detok.finish().unwrap();
        assert_eq!(fin.text, "");
    }

    #[test]
    fn test_truncated_utf8_flushed_on_finish() {
        let mut dec = BytePieceMockDecoder::new();
        let crab = "🦀".as_bytes();
        dec.insert_bytes(1, b"ok", false);
        dec.insert_bytes(2, &crab[..2], false);

        let mut detok = FastIncrementalDetokenizer::new(&dec, DetokenizerConfig::default());
        assert_eq!(detok.push_token(1).unwrap().text, "ok");
        assert_eq!(detok.push_token(2).unwrap().text, "");
        assert_eq!(detok.finish().unwrap().text, "\u{FFFD}");
    }

    #[test]
    fn test_special_tokens_spacing_and_cleanup_spaces() {
        let mut dec = BytePieceMockDecoder::new();
        dec.insert_bytes(1, b"Hello", false);
        dec.insert_bytes(2, b" ", false);
        dec.insert_bytes(3, b".", false);
        dec.insert_bytes(4, b"It", false);
        dec.insert_bytes(5, b" 's", false);
        dec.insert_bytes(6, b"<|eos|>", true);
        dec.insert_bytes(7, b"next", false);

        // skip_special_tokens = false, spaces_between_special_tokens = true
        let mut detok_spaced = FastIncrementalDetokenizer::new(
            &dec,
            DetokenizerConfig {
                skip_special_tokens: false,
                spaces_between_special_tokens: true,
                clean_up_tokenization_spaces: false,
                stop_strings: vec![],
                include_stop_str_in_output: false,
            },
        );
        let mut out_spaced = String::new();
        for id in [1, 6, 7] {
            out_spaced.push_str(&detok_spaced.push_token(id).unwrap().text);
        }
        out_spaced.push_str(&detok_spaced.finish().unwrap().text);
        assert_eq!(out_spaced, "Hello <|eos|> next");

        // spaces_between_special_tokens = false
        let mut detok_raw = FastIncrementalDetokenizer::new(
            &dec,
            DetokenizerConfig {
                skip_special_tokens: false,
                spaces_between_special_tokens: false,
                clean_up_tokenization_spaces: false,
                stop_strings: vec![],
                include_stop_str_in_output: false,
            },
        );
        let mut out_raw = String::new();
        for id in [1, 6, 7] {
            out_raw.push_str(&detok_raw.push_token(id).unwrap().text);
        }
        out_raw.push_str(&detok_raw.finish().unwrap().text);
        assert_eq!(out_raw, "Hello<|eos|>next");

        // skip_special_tokens = true + clean_up_tokenization_spaces = true
        let mut detok_clean = FastIncrementalDetokenizer::new(
            &dec,
            DetokenizerConfig {
                skip_special_tokens: true,
                spaces_between_special_tokens: true,
                clean_up_tokenization_spaces: true,
                stop_strings: vec![],
                include_stop_str_in_output: false,
            },
        );
        let mut out_clean = String::new();
        for id in [1, 2, 3, 6, 4, 5] {
            out_clean.push_str(&detok_clean.push_token(id).unwrap().text);
        }
        out_clean.push_str(&detok_clean.finish().unwrap().text);
        assert_eq!(out_clean, "Hello.It's");
    }

    #[test]
    fn test_stop_string_matcher_lookback_and_include_flag() {
        // Without include_stop_str_in_output
        let mut m = StopStringMatcher::new(vec!["Observation:".into(), "STOP".into()], false);
        assert_eq!(m.push_str("Answer is 42.\n").text, "Answer is 42.\n");
        // Partial prefix "Obs" MUST be held back
        let s_partial = m.push_str("Obs");
        assert_eq!(s_partial.text, "");
        assert_eq!(s_partial.stop_match, None);

        // False alarm ("Obs" + "erve"): flushes held-back prefix!
        let s_false = m.push_str("erve ");
        assert_eq!(s_false.text, "Observe ");

        // Real match across boundary ("Observ" + "ation: tool")
        assert_eq!(m.push_str("Observ").text, "");
        let s_hit = m.push_str("ation: tool");
        assert_eq!(s_hit.text, "");
        assert_eq!(s_hit.stop_match.as_deref(), Some("Observation:"));
        assert!(m.is_stopped());

        // With include_stop_str_in_output = true and multi-byte UTF-8 boundary
        let mut m2 = StopStringMatcher::new(vec!["🦀END".into()], true);
        let a = m2.push_str("ok 🦀");
        assert_eq!(a.text, "ok "); // held back "🦀" at valid char boundary!
        let b = m2.push_str("END trailing");
        assert_eq!(b.text, "🦀END");
        assert_eq!(b.stop_match.as_deref(), Some("🦀END"));
    }

    #[cfg(feature = "native")]
    #[test]
    fn test_native_tokenizers_crate_adapter() {
        use std::str::FromStr;
        use tokenizers::AddedToken;

        let tok_json = r#"{
            "version": "1.0",
            "model": {
                "type": "WordLevel",
                "vocab": {"hello": 0, "world": 1, "<unk>": 2},
                "unk_token": "<unk>"
            }
        }"#;
        let mut tok = tokenizers::Tokenizer::from_str(tok_json).unwrap();
        tok.add_special_tokens(&[AddedToken::from("<|eos|>", true)]);
        let eos_id = tok.token_to_id("<|eos|>").unwrap();

        let mut detok = NativeIncrementalDetokenizer::new(
            &tok,
            DetokenizerConfig {
                skip_special_tokens: false,
                spaces_between_special_tokens: true,
                clean_up_tokenization_spaces: false,
                stop_strings: vec!["world".to_string()],
                include_stop_str_in_output: true,
            },
        );
        let s1 = detok.push_token(0).unwrap();
        assert_eq!(s1.text, "hello");
        let s2 = detok.push_token(eos_id).unwrap();
        assert_eq!(s2.text, " <|eos|>");
        let s3 = detok.push_token(1).unwrap();
        assert_eq!(s3.text, " world");
        assert_eq!(s3.stop_match.as_deref(), Some("world"));
        assert_eq!(detok.stop_reason(), Some(StopReason::StopString("world".into())));
    }

    #[test]
    fn test_incomplete_utf8_followed_by_special_token_holds_back_fffd_without_deadlock() {
        let mut dec = BytePieceMockDecoder::new();
        let crab = "🦀".as_bytes();
        dec.insert_bytes(1, &crab[..1], false);
        dec.insert_bytes(2, b"<|sp1|>", true);
        dec.insert_bytes(3, b"hello", false);

        for spaces in [true, false] {
            let cfg = DetokenizerConfig {
                skip_special_tokens: false,
                spaces_between_special_tokens: spaces,
                clean_up_tokenization_spaces: false,
                stop_strings: vec![],
                include_stop_str_in_output: false,
            };

            // Case A: [0xF0, <|sp1|>] -> held back until finish(), zero mid-stream U+FFFD
            let mut d1 = FastIncrementalDetokenizer::new(&dec, cfg.clone());
            let s1 = d1.push_token(1).unwrap();
            assert_eq!(s1.text, "");
            let s2 = d1.push_token(2).unwrap();
            assert_eq!(s2.text, "");
            assert!(!s2.text.contains('\u{FFFD}'));
            let fin = d1.finish().unwrap();
            assert_eq!(fin.text, d1.decode_full(&[1, 2]).unwrap());

            // Case B: [0xF0, <|sp1|>, "hello"] -> commits once non-special token follows (no deadlock)
            let mut d2 = FastIncrementalDetokenizer::new(&dec, cfg);
            assert_eq!(d2.push_token(1).unwrap().text, "");
            assert_eq!(d2.push_token(2).unwrap().text, "");
            let mut total = String::new();
            total.push_str(&d2.push_token(3).unwrap().text);
            for _ in 0..(MAX_WINDOW + 8) {
                total.push_str(&d2.push_token(3).unwrap().text);
            }
            total.push_str(&d2.finish().unwrap().text);
            let mut ids = vec![1, 2, 3];
            ids.extend(std::iter::repeat(3).take(MAX_WINDOW + 8));
            assert_eq!(total, d2.decode_full(&ids).unwrap());
        }
    }
}
