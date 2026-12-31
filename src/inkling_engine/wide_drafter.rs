//! General-purpose, strictly-lossless wide speculative drafter (`M <= 128`) for `C=1` decode.
//!
//! Combines two domain-agnostic, schema-free predictors:
//! 1. Exact suffix matching (`SuffixDecoding`, arXiv:2411.04975): matches repeated token spans
//!    of length >= 6 with >= 23 continuation tokens.
//! 2. Schema-free repeating-record prediction: detects >= 3 consecutive structurally identical
//!    records (JSON arrays, CSV/Markdown tables, YAML lists, SQL rows, table-driven tests, logs)
//!    with constant fields, constant-step linear counters (e.g. +1, +2, +10), or period-2/3
//!    cyclic enums, and synthesizes up to 127 continuation tokens bucketed to `{24,32,48,64,96,128}`.
//!
//! Every drafted token is verified bit-exact by the unmodified target model.

use std::collections::HashMap;
use std::sync::Arc;

#[derive(Clone, Debug)]
enum TokClass {
    PureDigits(String),
    PrefixDigits(String, String),
    Other,
}

#[derive(Clone, Debug)]
enum Atom {
    Tok(i32),
    Num {
        prefix: String,
        val: i64,
        width: usize,
        leading_zero: bool,
    },
}

#[derive(Clone, Debug)]
enum FieldRule {
    FixedTok(i32),
    CycleTok(Vec<i32>, usize), // (cycle_vals, start_idx_for_next)
    LinearNum {
        prefix: String,
        base: i64, // value in last completed record R2
        step: i64, // 1st finite difference (d1)
        accel: i64, // 2nd finite difference (d2, 0 for linear)
        width: usize,
        leading_zero: bool,
    },
    CycleNum {
        prefix: String,
        vals: Vec<i64>,
        start_idx: usize,
        width: usize,
        leading_zero: bool,
    },
}

pub struct WideStructuredDrafter {
    tokenizer: Arc<tokenizers::Tokenizer>,
    tok_class: Vec<TokClass>,
    pub max_m: usize,
}

impl WideStructuredDrafter {
    pub fn new(tokenizer: Arc<tokenizers::Tokenizer>, unpadded_vocab_size: usize) -> Self {
        let max_m = std::env::var("SPARK_PLUG_WIDE_SPEC_MAX_M")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(256)
            .clamp(16, 256);
        let mut tok_class = vec![TokClass::Other; unpadded_vocab_size];
        for id in 0..unpadded_vocab_size {
            if let Ok(s) = tokenizer.decode(&[id as u32], false) {
                if s.is_empty() || s.len() > 24 {
                    continue;
                }
                let bytes = s.as_bytes();
                if bytes.iter().all(|b| b.is_ascii_digit()) {
                    tok_class[id] = TokClass::PureDigits(s);
                } else if bytes.last().is_some_and(|b| b.is_ascii_digit()) {
                    let mut split = bytes.len();
                    while split > 0 && bytes[split - 1].is_ascii_digit() {
                        split -= 1;
                    }
                    if split > 0 && split < bytes.len() && s.is_char_boundary(split) {
                        let pref = &s[..split];
                        let digs = &s[split..];
                        // Allow clean prefix+digit tokens like " 1", "_1", "#1", ":1", "item_0"
                        if !pref.contains('\u{FFFD}') && digs.len() <= 8 {
                            tok_class[id] =
                                TokClass::PrefixDigits(pref.to_string(), digs.to_string());
                        }
                    }
                }
            }
        }
        Self {
            tokenizer,
            tok_class,
            max_m,
        }
    }

    #[inline]
    fn class_of(&self, tok: i32) -> &TokClass {
        if tok >= 0 && (tok as usize) < self.tok_class.len() {
            &self.tok_class[tok as usize]
        } else {
            &TokClass::Other
        }
    }

    #[inline]
    fn is_structural(&self, tok: i32) -> bool {
        matches!(self.class_of(tok), TokClass::Other)
    }

    fn parse_atoms(&self, slice: &[i32]) -> Vec<Atom> {
        let mut atoms = Vec::with_capacity(slice.len());
        let mut i = 0usize;
        while i < slice.len() {
            match self.class_of(slice[i]) {
                TokClass::PureDigits(d0) => {
                    let mut s = d0.clone();
                    let mut j = i + 1;
                    while j < slice.len() {
                        if let TokClass::PureDigits(dj) = self.class_of(slice[j]) {
                            if s.len() + dj.len() <= 12 {
                                s.push_str(dj);
                                j += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    if let Ok(val) = s.parse::<i64>() {
                        let leading_zero = s.len() > 1 && s.starts_with('0');
                        atoms.push(Atom::Num {
                            prefix: String::new(),
                            val,
                            width: s.len(),
                            leading_zero,
                        });
                    } else {
                        for &t in &slice[i..j] {
                            atoms.push(Atom::Tok(t));
                        }
                    }
                    i = j;
                }
                TokClass::PrefixDigits(pref, d0) => {
                    let mut s = d0.clone();
                    let mut j = i + 1;
                    while j < slice.len() {
                        if let TokClass::PureDigits(dj) = self.class_of(slice[j]) {
                            if s.len() + dj.len() <= 12 {
                                s.push_str(dj);
                                j += 1;
                                continue;
                            }
                        }
                        break;
                    }
                    if let Ok(val) = s.parse::<i64>() {
                        let leading_zero = s.len() > 1 && s.starts_with('0');
                        atoms.push(Atom::Num {
                            prefix: pref.clone(),
                            val,
                            width: s.len(),
                            leading_zero,
                        });
                    } else {
                        for &t in &slice[i..j] {
                            atoms.push(Atom::Tok(t));
                        }
                    }
                    i = j;
                }
                TokClass::Other => {
                    atoms.push(Atom::Tok(slice[i]));
                    i += 1;
                }
            }
        }
        atoms
    }

    fn encode_num_atom(
        &self,
        prefix: &str,
        val: i64,
        width: usize,
        leading_zero: bool,
        enc_cache: &mut HashMap<String, Vec<i32>>,
        out: &mut Vec<i32>,
    ) -> bool {
        if !(0..=999_999_999).contains(&val) {
            return false;
        }
        let s = if leading_zero {
            format!("{}{:0width$}", prefix, val, width = width)
        } else {
            format!("{}{}", prefix, val)
        };
        if let Some(cached) = enc_cache.get(&s) {
            out.extend_from_slice(cached);
            return true;
        }
        match self.tokenizer.encode(s.as_str(), false) {
            Ok(enc) => {
                let ids: Vec<i32> = enc.get_ids().iter().map(|&id| id as i32).collect();
                if ids.is_empty() {
                    return false;
                }
                out.extend_from_slice(&ids);
                enc_cache.insert(s, ids);
                true
            }
            Err(_) => false,
        }
    }

    fn synthesize_record(
        &self,
        rules: &[FieldRule],
        step_idx: usize, // 1 = R3 (next record after R2), 2 = R4, ...
        enc_cache: &mut HashMap<String, Vec<i32>>,
        out: &mut Vec<i32>,
    ) -> bool {
        for r in rules {
            match r {
                FieldRule::FixedTok(t) => out.push(*t),
                FieldRule::CycleTok(vals, start_idx) => {
                    let idx = (start_idx + step_idx - 1) % vals.len();
                    out.push(vals[idx]);
                }
                FieldRule::LinearNum {
                    prefix,
                    base,
                    step,
                    accel,
                    width,
                    leading_zero,
                } => {
                    let k = step_idx as i64;
                    let Some(term1) = step.checked_mul(k) else {
                        return false;
                    };
                    let Some(tri) = k.checked_mul(k + 1).map(|v| v / 2) else {
                        return false;
                    };
                    let Some(term2) = accel.checked_mul(tri) else {
                        return false;
                    };
                    let Some(val) = base.checked_add(term1).and_then(|v| v.checked_add(term2)) else {
                        return false;
                    };
                    if !self.encode_num_atom(prefix, val, *width, *leading_zero, enc_cache, out) {
                        return false;
                    }
                }
                FieldRule::CycleNum {
                    prefix,
                    vals,
                    start_idx,
                    width,
                    leading_zero,
                } => {
                    let idx = (start_idx + step_idx - 1) % vals.len();
                    if !self.encode_num_atom(
                        prefix,
                        vals[idx],
                        *width,
                        *leading_zero,
                        enc_cache,
                        out,
                    ) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn bucket_len(total_avail: usize, cap_m: usize) -> Option<usize> {
        let hi = total_avail.min(cap_m);
        if hi < 24 {
            return None;
        }
        const BUCKETS: [usize; 8] = [256, 192, 128, 96, 64, 48, 32, 24];
        for b in BUCKETS {
            if b <= hi {
                return Some(b);
            }
        }
        None
    }

    fn try_exact_suffix(&self, seq: &[i32], cap_m: usize) -> Option<Vec<i32>> {
        let n = seq.len();
        if n < 64 || cap_m < 32 {
            return None;
        }
        let min_match = 28usize;
        let max_cont = cap_m - 1;
        let tail_key = &seq[n - min_match..n];
        let search_start = n.saturating_sub(4096);
        let mut best_match_len = 0usize;
        let mut best_end = 0usize;

        // Scan backwards for exact occurrences of the trailing 6-gram with >= 23 continuation tokens
        let mut pos = n.saturating_sub(min_match + 31);
        while pos > search_start {
            pos -= 1;
            if &seq[pos..pos + min_match] == tail_key {
                let mut mlen = min_match;
                while mlen < 48 && pos >= mlen && n >= mlen + 1 && seq[pos - mlen] == seq[n - 1 - mlen]
                {
                    mlen += 1;
                }
                let match_end = pos + min_match;
                let avail_cont = n - match_end;
                if avail_cont >= 31 && mlen > best_match_len {
                    best_match_len = mlen;
                    best_end = match_end;
                    if mlen >= 32 {
                        break;
                    }
                }
            }
        }
        if best_match_len == 0 {
            return None;
        }
        let cont_n = (n - best_end).min(max_cont);
        let bucket = Self::bucket_len(1 + cont_n, cap_m)?;
        let mut out = Vec::with_capacity(bucket);
        out.push(seq[n - 1]);
        out.extend_from_slice(&seq[best_end..best_end + (bucket - 1)]);
        Some(out)
    }

    fn try_repeating_record(&self, seq: &[i32], cap_m: usize) -> Option<Vec<i32>> {
        let n = seq.len();
        if n < 24 || cap_m < 24 {
            return None;
        }
        let max_cont = cap_m - 1;
        let mut enc_cache: HashMap<String, Vec<i32>> = HashMap::new();

        // Collect candidate anchor ends: 3-grams (>=2 structural) first, then compact 2-grams (2 structural)
        let mut anchor_cands: Vec<(usize, usize)> = Vec::with_capacity(20);
        let scan_back = 48usize.min(n.saturating_sub(4));
        for back in 0..=scan_back {
            let e = n - back;
            if e < 3 {
                break;
            }
            let pat = &seq[e - 3..e];
            let struct_cnt = pat.iter().filter(|&&t| self.is_structural(t)).count();
            if struct_cnt >= 2 {
                anchor_cands.push((e, 3));
                if anchor_cands.len() >= 12 {
                    break;
                }
            }
        }
        let scan_back2 = 24usize.min(n.saturating_sub(3));
        for back in 0..=scan_back2 {
            let e = n - back;
            if e < 2 {
                break;
            }
            let pat = &seq[e - 2..e];
            if pat.iter().all(|&t| self.is_structural(t)) {
                anchor_cands.push((e, 2));
                if anchor_cands.len() >= 20 {
                    break;
                }
            }
        }
        let scan_back1 = 16usize.min(n.saturating_sub(2));
        for back in 0..=scan_back1 {
            let e = n - back;
            if e < 1 {
                break;
            }
            if self.is_structural(seq[e - 1]) {
                anchor_cands.push((e, 1));
                if anchor_cands.len() >= 28 {
                    break;
                }
            }
        }

        for (e, plen) in anchor_cands {
            let pat = &seq[e - plen..e];
            // Find up to 4 prior occurrences of pat separated by [3, 256] tokens
            let mut ends = [0usize; 5];
            ends[0] = e;
            let mut found = 1usize;
            let mut cur = e;
            while found < 5 && cur >= plen + 3 {
                let min_p = cur.saturating_sub(256).max(plen);
                let max_p = cur.saturating_sub(3);
                let mut hit = None;
                let mut p = max_p;
                while p >= min_p {
                    if &seq[p - plen..p] == pat {
                        hit = Some(p);
                        break;
                    }
                    if p == min_p {
                        break;
                    }
                    p -= 1;
                }
                if let Some(hp) = hit {
                    if found >= 2 {
                        let prev_per = ends[found - 2] - ends[found - 1];
                        let cur_per = cur - hp;
                        if prev_per.abs_diff(cur_per) > 6 {
                            break;
                        }
                    }
                    ends[found] = hp;
                    found += 1;
                    cur = hp;
                } else {
                    break;
                }
            }
            // Require at least 3 completed records (ends[0..=3]: R0, R1, R2) for rock-solid confirmation
            if found < 4 {
                continue;
            }
            let r0 = self.parse_atoms(&seq[ends[3]..ends[2]]);
            let r1 = self.parse_atoms(&seq[ends[2]..ends[1]]);
            let r2 = self.parse_atoms(&seq[ends[1]..ends[0]]);
            let r_prev = if found >= 5 {
                Some(self.parse_atoms(&seq[ends[4]..ends[3]]))
            } else {
                None
            };

            let k = r2.len();
            if k < 3 || r0.len() != k || r1.len() != k {
                continue;
            }
            let has_rprev = r_prev.as_ref().is_some_and(|rp| rp.len() == k);

            let mut rules = Vec::with_capacity(k);
            let mut fixed_struct = 0usize;
            let mut ok = true;

            for j in 0..k {
                match (&r0[j], &r1[j], &r2[j]) {
                    (Atom::Tok(t0), Atom::Tok(t1), Atom::Tok(t2)) => {
                        if t0 == t1 && t1 == t2 {
                            fixed_struct += 1;
                            rules.push(FieldRule::FixedTok(*t2));
                        } else if t2 == t0 && has_rprev {
                            // Period-2 cycle confirmed across 4 records: t_{-1} == t1 && t2 == t0
                            if let Some(Atom::Tok(tm1)) = r_prev.as_ref().map(|rp| &rp[j]) {
                                if tm1 == t1 {
                                    rules.push(FieldRule::CycleTok(vec![*t0, *t1], 1));
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        } else if has_rprev {
                            // Period-3 cycle confirmed across 4 records: t_{-1} == t2
                            if let Some(Atom::Tok(tm1)) = r_prev.as_ref().map(|rp| &rp[j]) {
                                if tm1 == t2 {
                                    rules.push(FieldRule::CycleTok(vec![*t0, *t1, *t2], 0));
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    (
                        Atom::Num {
                            prefix: p0,
                            val: v0,
                            width: w0,
                            leading_zero: lz0,
                        },
                        Atom::Num {
                            prefix: p1,
                            val: v1,
                            width: w1,
                            leading_zero: lz1,
                        },
                        Atom::Num {
                            prefix: p2,
                            val: v2,
                            width: w2,
                            leading_zero: lz2,
                        },
                    ) if p0 == p1 && p1 == p2 => {
                        let d1_a = v2 - v1;
                        let d1_b = v1 - v0;
                        let width = (*w0).max(*w1).max(*w2);
                        let lz = *lz0 || *lz1 || *lz2;
                        if d1_a == d1_b && d1_a.abs() <= 10_000 {
                            if !p2.is_empty() {
                                fixed_struct += 1;
                            }
                            rules.push(FieldRule::LinearNum {
                                prefix: p2.clone(),
                                base: *v2,
                                step: d1_a,
                                accel: 0,
                                width,
                                leading_zero: lz,
                            });
                        } else if has_rprev {
                            if let Some(Atom::Num { val: vm1, .. }) =
                                r_prev.as_ref().map(|rp| &rp[j])
                            {
                                let d1_c = v0 - vm1;
                                let d2_a = d1_a - d1_b;
                                let d2_b = d1_b - d1_c;
                                if d2_a == d2_b && d2_a.abs() <= 1000 && d1_a.abs() <= 50_000 {
                                    if !p2.is_empty() {
                                        fixed_struct += 1;
                                    }
                                    rules.push(FieldRule::LinearNum {
                                        prefix: p2.clone(),
                                        base: *v2,
                                        step: d1_a,
                                        accel: d2_a,
                                        width,
                                        leading_zero: lz,
                                    });
                                } else if v2 == v0 && vm1 == v1 {
                                    rules.push(FieldRule::CycleNum {
                                        prefix: p2.clone(),
                                        vals: vec![*v0, *v1],
                                        start_idx: 1,
                                        width,
                                        leading_zero: lz,
                                    });
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        } else if v2 == v0 && has_rprev {
                            if let Some(Atom::Num { val: vm1, .. }) =
                                r_prev.as_ref().map(|rp| &rp[j])
                            {
                                if vm1 == v1 {
                                    rules.push(FieldRule::CycleNum {
                                        prefix: p2.clone(),
                                        vals: vec![*v0, *v1],
                                        start_idx: 1,
                                        width,
                                        leading_zero: lz,
                                    });
                                } else {
                                    ok = false;
                                    break;
                                }
                            } else {
                                ok = false;
                                break;
                            }
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }

            let min_fs = if plen <= 2 { 2 } else { 3 };
            let has_advancing_num = rules.iter().any(|r| matches!(r, FieldRule::LinearNum { step, accel, .. } if *step != 0 || *accel != 0));
            if plen == 1 && (!has_rprev || !has_advancing_num) { continue; }
            if !ok || fixed_struct < min_fs || fixed_struct * 2 < k {
                continue;
            }

            // Synthesize R3 and verify cur_prefix matches the start of R3 verbatim!
            let cur_prefix = &seq[e..n];
            let mut r3_toks = Vec::with_capacity(k * 2);
            if !self.synthesize_record(&rules, 1, &mut enc_cache, &mut r3_toks) {
                continue;
            }
            if cur_prefix.len() > r3_toks.len() || &r3_toks[..cur_prefix.len()] != cur_prefix {
                continue;
            }

            let mut synth = Vec::with_capacity(max_cont + 32);
            synth.extend_from_slice(&r3_toks[cur_prefix.len()..]);
            let mut step = 2usize;
            while synth.len() < max_cont && step <= 80 {
                if !self.synthesize_record(&rules, step, &mut enc_cache, &mut synth) {
                    break;
                }
                step += 1;
            }
            if synth.len() < 23 {
                continue;
            }
            if let Some(bucket) = Self::bucket_len(1 + synth.len(), cap_m) {
                let mut out = Vec::with_capacity(bucket);
                out.push(seq[n - 1]);
                out.extend_from_slice(&synth[..bucket - 1]);
                return Some(out);
            }
        }
        None
    }

    /// Attempt to synthesize a wide linear draft (`v_len` in `{24, 32, 48, 64, 96, 128}`)
    /// starting with `anchor_tok` (`out[0] == anchor_tok`).
    /// Returns `None` if no high-confidence repeating structure or exact suffix is detected.
    pub fn try_wide_draft(&self, hist: &[i32], anchor_tok: i32, max_m: usize) -> Option<Vec<i32>> {
        let cap_m = max_m.min(self.max_m);
        if cap_m < 24 || hist.len() < 20 {
            return None;
        }
        let take = hist.len().min(768);
        let mut seq = Vec::with_capacity(take + 1);
        seq.extend_from_slice(&hist[hist.len() - take..]);
        seq.push(anchor_tok);

        // 1. General repeating-record predictor (JSON/CSV/tables/SQL/tests)
        if let Some(v) = self.try_repeating_record(&seq, cap_m) {
            return Some(v);
        }
        // 2. General exact suffix match (SuffixDecoding)
        self.try_exact_suffix(&seq, cap_m)
    }
}
