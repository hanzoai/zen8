//! Native Rust 5-Layer Contamination Firewall (`zen8 decontaminate`).
//!
//! Generic, open-source zero-leakage benchmark guard accepting ANY user-supplied
//! `--holdouts` directory (JSONL / JSON / TXT). Zero private holdout data is bundled.
//!
//! Enforces 5 orthogonal detection layers on every candidate training example:
//! 1. Temporal Cutoff Gate (optional `--cutoff-date YYYY-MM-DD`).
//! 2. Normalized Exact String Match (full text and question stem).
//! 3. Problem-ID / Contest-ID / Title / URL Blocklist (metadata + inline URLs).
//! 4. Word Shingle Overlap:
//!    - `>= 1` matching 13-gram shingle (plus 8-gram for short 8..18-word holdouts),
//!    - `>= 15%` (`0.15`) 10-gram Jaccard similarity.
//! 5. Token-IDF Cosine Similarity (`>= 0.55` default) over stemmed content unigrams + bigrams
//!    to quarantine near-paraphrases even when every 13-gram is broken.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;

const STOPWORDS: &[&str] = &[
    "the", "of", "a", "an", "is", "are", "was", "were", "be", "been", "being", "in", "to", "for",
    "that", "which", "all", "and", "or", "on", "by", "as", "at", "from", "with", "it", "its",
    "this", "these", "those", "if", "such", "there", "then", "than", "when", "where", "who",
    "whose", "into", "out", "over", "under", "can", "may", "will", "would", "should", "must",
    "has", "have", "had", "does", "do", "did", "not", "no", "one", "two", "following", "given",
    "suppose", "consider", "find", "let", "what", "how", "many", "you", "your", "we", "our",
    "they", "their", "each", "any", "some", "more", "most", "output", "input", "print", "return",
    "integer", "integers", "number", "numbers", "line", "lines", "first", "second", "contains",
    "single", "case", "cases", "test",
];

/// A single holdout benchmark item loaded from user-supplied `--holdouts`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HoldoutRecord {
    pub suite: String,
    pub item_id: String,
    pub text: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub contest_id: String,
    #[serde(default)]
    pub problem_id: String,
    #[serde(default)]
    pub urls: Vec<String>,
}

/// Optional candidate metadata checked by Layer 1 (temporal) and Layer 3 (blocklist).
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct CandidateMeta {
    pub id: Option<String>,
    pub problem_id: Option<String>,
    pub contest_id: Option<String>,
    pub title: Option<String>,
    pub url: Option<String>,
    pub date: Option<String>,
}

/// Firewall verdict for a candidate training example.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FirewallVerdict {
    pub clean: bool,
    pub reason: String,
    pub matched_suite: Option<String>,
    pub matched_id: Option<String>,
    pub score: f64,
    pub matched_fragment: Option<String>,
}

/// Summary report written by `run_decontaminate_jsonl`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DecontaminationReport {
    pub holdout_items_indexed: usize,
    pub holdout_suites: BTreeMap<String, usize>,
    pub scanned: usize,
    pub accepted: usize,
    pub quarantined: usize,
    pub leakage_rate_pct: f64,
    pub quarantined_by_reason: BTreeMap<String, usize>,
    pub quarantined_by_suite: BTreeMap<String, usize>,
    pub jaccard10_threshold: f64,
    pub cosine_threshold: f64,
    pub cutoff_date: Option<String>,
}

fn light_stem(tok: &str) -> String {
    if tok.len() <= 4 || tok.chars().all(|c| c.is_ascii_digit()) {
        return tok.to_string();
    }
    for suf in [
        "ations", "ation", "ising", "izing", "ments", "ment", "ities", "ity", "ing", "ed", "es",
        "s",
    ] {
        if let Some(stem) = tok.strip_suffix(suf) {
            if stem.len() >= 3 {
                return stem.to_string();
            }
        }
    }
    tok.to_string()
}

/// Strip common LaTeX wrappers and normalize to lowercase space-separated alphanumeric tokens.
pub fn normalize_text(text: &str) -> String {
    let mut cleaned = text.replace('$', " ").replace('\\', " ");
    for cmd in [
        "textbf",
        "textit",
        "mathrm",
        "mathbf",
        "text",
        "displaystyle",
        "operatorname",
        "mathbb",
        "mathcal",
        "frac",
    ] {
        cleaned = cleaned.replace(cmd, " ");
    }
    let mut out = String::with_capacity(cleaned.len());
    let mut in_word = false;
    for ch in cleaned.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            in_word = true;
        } else if in_word {
            out.push(' ');
            in_word = false;
        }
    }
    out.trim().to_string()
}

/// Extract multiple-choice question stem prior to `(A)` / `A)` choices if present.
pub fn extract_question_stem(text: &str) -> String {
    for marker in ["\n(A)", "\nA)", "\nA.", "\n(a)", "\na)"] {
        if let Some(idx) = text.find(marker) {
            let head = text[..idx].trim();
            if head.len() >= 30 {
                return head.to_string();
            }
        }
    }
    text.trim().to_string()
}

fn is_trivial_shingle(gram: &[&str]) -> bool {
    let non_num: HashSet<&str> = gram
        .iter()
        .copied()
        .filter(|t| !t.chars().all(|c| c.is_ascii_digit()))
        .collect();
    non_num.len() < 3
}

fn word_ngrams(tokens: &[&str], n: usize) -> HashSet<String> {
    if tokens.len() < n || n == 0 {
        return HashSet::new();
    }
    let mut out = HashSet::with_capacity(tokens.len() - n + 1);
    for win in tokens.windows(n) {
        if is_trivial_shingle(win) {
            continue;
        }
        out.insert(win.join(" "));
    }
    out
}

fn content_features(tokens: &[&str], stopwords: &HashSet<&str>) -> HashMap<String, usize> {
    let stemmed: Vec<String> = tokens
        .iter()
        .filter(|t| t.len() >= 2 && !stopwords.contains(**t))
        .map(|t| light_stem(t))
        .collect();
    let mut feats: HashMap<String, usize> = HashMap::new();
    for s in &stemmed {
        *feats.entry(s.clone()).or_insert(0) += 1;
    }
    for win in stemmed.windows(2) {
        *feats.entry(format!("{}_{}", win[0], win[1])).or_insert(0) += 1;
    }
    feats
}

fn normalize_url(raw: &str) -> String {
    let mut u = raw.trim().to_ascii_lowercase();
    for pref in ["https://www.", "http://www.", "https://", "http://"] {
        if let Some(rest) = u.strip_prefix(pref) {
            u = rest.to_string();
            break;
        }
    }
    u.trim_end_matches(&['/', '.', ',', ';', ')', ']', '>'][..])
        .to_string()
}

fn extract_inline_urls(text: &str) -> Vec<String> {
    let mut urls = Vec::new();
    for tok in text.split_whitespace() {
        let trimmed = tok.trim_matches(&['(', ')', '[', ']', '{', '}', '<', '>', '"', '\''][..]);
        if trimmed.starts_with("http://") || trimmed.starts_with("https://") {
            let u = normalize_url(trimmed);
            if u.len() >= 10 {
                urls.push(u);
            }
        }
    }
    urls
}

fn extract_iso_date(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    if bytes.len() < 10 {
        return None;
    }
    for i in 0..=bytes.len() - 10 {
        let sub = &bytes[i..i + 10];
        if sub[0] == b'2'
            && sub[1] == b'0'
            && sub[2].is_ascii_digit()
            && sub[3].is_ascii_digit()
            && sub[4] == b'-'
            && sub[5].is_ascii_digit()
            && sub[6].is_ascii_digit()
            && sub[7] == b'-'
            && sub[8].is_ascii_digit()
            && sub[9].is_ascii_digit()
        {
            return String::from_utf8(sub.to_vec()).ok();
        }
    }
    None
}

/// Multi-layer zero-leakage Contamination Firewall.
pub struct ContaminationFirewall {
    pub jaccard10_threshold: f64,
    pub cosine_threshold: f64,
    pub cutoff_date: Option<String>,
    pub suite_counts: BTreeMap<String, usize>,
    stopwords: HashSet<&'static str>,
    rec_meta: Vec<(String, String)>,
    exact_map: HashMap<String, (String, String)>,
    id_blocklist: HashMap<String, (String, String)>,
    contest_blocklist: HashMap<String, (String, String)>,
    title_blocklist: HashMap<String, (String, String)>,
    url_blocklist: HashMap<String, (String, String)>,
    ng13_index: HashMap<String, (String, String)>,
    ng8_short_index: HashMap<String, (String, String)>,
    ng10_postings: HashMap<String, Vec<usize>>,
    rec_ng10_len: Vec<usize>,
    idf: HashMap<String, f64>,
    tfidf_postings: HashMap<String, Vec<(usize, f64)>>,
}

impl ContaminationFirewall {
    pub fn new(
        records: Vec<HoldoutRecord>,
        jaccard10_threshold: f64,
        cosine_threshold: f64,
        cutoff_date: Option<String>,
    ) -> Self {
        let stopwords: HashSet<&'static str> = STOPWORDS.iter().copied().collect();
        let mut suite_counts: BTreeMap<String, usize> = BTreeMap::new();
        let mut rec_meta = Vec::with_capacity(records.len());
        let mut exact_map = HashMap::new();
        let mut id_blocklist = HashMap::new();
        let mut contest_blocklist = HashMap::new();
        let mut title_blocklist = HashMap::new();
        let mut url_blocklist = HashMap::new();
        let mut ng13_index = HashMap::new();
        let mut ng8_short_index = HashMap::new();
        let mut ng10_postings: HashMap<String, Vec<usize>> = HashMap::new();
        let mut rec_ng10_len = Vec::with_capacity(records.len());

        let mut raw_feats: Vec<HashMap<String, usize>> = Vec::with_capacity(records.len());
        let mut df: HashMap<String, usize> = HashMap::new();

        for (idx, rec) in records.into_iter().enumerate() {
            *suite_counts.entry(rec.suite.clone()).or_insert(0) += 1;
            let meta = (rec.suite.clone(), rec.item_id.clone());
            rec_meta.push(meta.clone());

            for raw_id in [&rec.problem_id, &rec.item_id] {
                let tok = raw_id.trim().to_ascii_lowercase();
                if !tok.is_empty()
                    && (tok.len() >= 6
                        || tok.contains('_')
                        || tok.contains('-')
                        || tok.chars().any(|c| c.is_ascii_digit()))
                    && (!tok.chars().all(|c| c.is_ascii_digit()) || tok.len() >= 4)
                {
                    id_blocklist.entry(tok).or_insert_with(|| meta.clone());
                }
            }
            if rec.contest_id.trim().len() >= 4 {
                contest_blocklist
                    .entry(rec.contest_id.trim().to_ascii_lowercase())
                    .or_insert_with(|| meta.clone());
            }
            if !rec.title.is_empty() {
                let tn = normalize_text(&rec.title);
                if tn.len() >= 12 && tn.split_whitespace().count() >= 2 {
                    title_blocklist.entry(tn).or_insert_with(|| meta.clone());
                }
            }
            for u in &rec.urls {
                let un = normalize_url(u);
                if un.len() >= 10 {
                    url_blocklist.entry(un).or_insert_with(|| meta.clone());
                }
            }

            let norm = normalize_text(&rec.text);
            let stem_norm = normalize_text(&extract_question_stem(&rec.text));
            if norm.len() >= 25 {
                exact_map.entry(norm.clone()).or_insert_with(|| meta.clone());
            }
            if stem_norm.len() >= 25 {
                exact_map.entry(stem_norm).or_insert_with(|| meta.clone());
            }

            let toks: Vec<&str> = norm.split_whitespace().collect();
            for g13 in word_ngrams(&toks, 13) {
                ng13_index.entry(g13).or_insert_with(|| meta.clone());
            }
            if (8..18).contains(&toks.len()) {
                for g8 in word_ngrams(&toks, 8) {
                    ng8_short_index.entry(g8).or_insert_with(|| meta.clone());
                }
            }
            let ng10 = word_ngrams(&toks, 10);
            rec_ng10_len.push(ng10.len());
            for g10 in ng10 {
                ng10_postings.entry(g10).or_default().push(idx);
            }

            let feats = content_features(&toks, &stopwords);
            for f in feats.keys() {
                *df.entry(f.clone()).or_insert(0) += 1;
            }
            raw_feats.push(feats);
        }

        let n_docs = raw_feats.iter().filter(|f| !f.is_empty()).count().max(1) as f64;
        let mut idf: HashMap<String, f64> = HashMap::with_capacity(df.len());
        for (f, c) in df {
            idf.insert(f, ((n_docs + 1.0) / (c as f64 + 1.0)).ln() + 1.0);
        }

        let mut tfidf_postings: HashMap<String, Vec<(usize, f64)>> = HashMap::new();
        for (idx, feats) in raw_feats.into_iter().enumerate() {
            if feats.is_empty() {
                continue;
            }
            let mut weights: Vec<(String, f64)> = Vec::with_capacity(feats.len());
            let mut sq = 0.0f64;
            for (f, tf) in feats {
                let w = (1.0 + (tf as f64).ln()) * idf[&f];
                sq += w * w;
                weights.push((f, w));
            }
            let norm_v = sq.sqrt();
            if norm_v > 0.0 {
                let inv = 1.0 / norm_v;
                for (f, w) in weights {
                    tfidf_postings.entry(f).or_default().push((idx, w * inv));
                }
            }
        }

        Self {
            jaccard10_threshold,
            cosine_threshold,
            cutoff_date,
            suite_counts,
            stopwords,
            rec_meta,
            exact_map,
            id_blocklist,
            contest_blocklist,
            title_blocklist,
            url_blocklist,
            ng13_index,
            ng8_short_index,
            ng10_postings,
            rec_ng10_len,
            idf,
            tfidf_postings,
        }
    }

    pub fn indexed_count(&self) -> usize {
        self.rec_meta.len()
    }

    /// Check one candidate text + optional metadata against all 5 firewall layers.
    pub fn check(&self, text: &str, meta: Option<&CandidateMeta>) -> FirewallVerdict {
        // Layer 1: Temporal cutoff gate
        if let (Some(cutoff), Some(m)) = (&self.cutoff_date, meta) {
            if let Some(ref d_raw) = m.date {
                if let Some(iso) = extract_iso_date(d_raw) {
                    if iso > *cutoff {
                        return FirewallVerdict {
                            clean: false,
                            reason: "temporal_post_cutoff".to_string(),
                            matched_suite: Some("temporal_cutoff".to_string()),
                            matched_id: Some(format!("date:{iso}")),
                            score: 1.0,
                            matched_fragment: Some(format!("date={iso} > {cutoff}")),
                        };
                    }
                }
            }
        }

        // Layer 3: ID / Contest / Title / URL blocklist
        if let Some(m) = meta {
            for candidate_id in [&m.problem_id, &m.id].into_iter().flatten() {
                let k = candidate_id.trim().to_ascii_lowercase();
                if let Some((suite, mid)) = self.id_blocklist.get(&k) {
                    return FirewallVerdict {
                        clean: false,
                        reason: "id_blocklist_match".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: 1.0,
                        matched_fragment: Some(k),
                    };
                }
            }
            if let Some(ref cid) = m.contest_id {
                let k = cid.trim().to_ascii_lowercase();
                if let Some((suite, mid)) = self.contest_blocklist.get(&k) {
                    return FirewallVerdict {
                        clean: false,
                        reason: "contest_id_blocklist_match".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: 1.0,
                        matched_fragment: Some(k),
                    };
                }
            }
            if let Some(ref title) = m.title {
                let tn = normalize_text(title);
                if let Some((suite, mid)) = self.title_blocklist.get(&tn) {
                    return FirewallVerdict {
                        clean: false,
                        reason: "title_blocklist_match".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: 1.0,
                        matched_fragment: Some(tn.chars().take(80).collect()),
                    };
                }
            }
            if let Some(ref url) = m.url {
                let un = normalize_url(url);
                if let Some((suite, mid)) = self.url_blocklist.get(&un) {
                    return FirewallVerdict {
                        clean: false,
                        reason: "url_blocklist_match".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: 1.0,
                        matched_fragment: Some(un),
                    };
                }
            }
        }
        for un in extract_inline_urls(text) {
            if let Some((suite, mid)) = self.url_blocklist.get(&un) {
                return FirewallVerdict {
                    clean: false,
                    reason: "url_blocklist_match".to_string(),
                    matched_suite: Some(suite.clone()),
                    matched_id: Some(mid.clone()),
                    score: 1.0,
                    matched_fragment: Some(un),
                };
            }
        }

        let norm = normalize_text(text);
        if norm.is_empty() {
            return FirewallVerdict {
                clean: true,
                reason: "empty_clean".to_string(),
                matched_suite: None,
                matched_id: None,
                score: 0.0,
                matched_fragment: None,
            };
        }

        // Layer 2: Normalized exact match (full text or question stem)
        if let Some((suite, mid)) = self.exact_map.get(&norm) {
            return FirewallVerdict {
                clean: false,
                reason: "exact_normalized_match".to_string(),
                matched_suite: Some(suite.clone()),
                matched_id: Some(mid.clone()),
                score: 1.0,
                matched_fragment: Some(norm.chars().take(80).collect()),
            };
        }
        let stem_norm = normalize_text(&extract_question_stem(text));
        if let Some((suite, mid)) = self.exact_map.get(&stem_norm) {
            return FirewallVerdict {
                clean: false,
                reason: "exact_stem_match".to_string(),
                matched_suite: Some(suite.clone()),
                matched_id: Some(mid.clone()),
                score: 1.0,
                matched_fragment: Some(stem_norm.chars().take(80).collect()),
            };
        }

        let toks: Vec<&str> = norm.split_whitespace().collect();

        // Layer 4a: 13-gram shingle overlap
        for g13 in word_ngrams(&toks, 13) {
            if let Some((suite, mid)) = self.ng13_index.get(&g13) {
                return FirewallVerdict {
                    clean: false,
                    reason: "ngram_13_overlap".to_string(),
                    matched_suite: Some(suite.clone()),
                    matched_id: Some(mid.clone()),
                    score: 1.0,
                    matched_fragment: Some(g13.chars().take(80).collect()),
                };
            }
        }

        // Layer 4b: Short-prompt 8-gram fallback
        if toks.len() >= 8 {
            for g8 in word_ngrams(&toks, 8) {
                if let Some((suite, mid)) = self.ng8_short_index.get(&g8) {
                    return FirewallVerdict {
                        clean: false,
                        reason: "ngram_8_short_overlap".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: 1.0,
                        matched_fragment: Some(g8.chars().take(80).collect()),
                    };
                }
            }
        }

        // Layer 4c: 10-gram Jaccard overlap
        let ng10 = word_ngrams(&toks, 10);
        if !ng10.is_empty() {
            let mut inter_counts: HashMap<usize, usize> = HashMap::new();
            for g10 in &ng10 {
                if let Some(postings) = self.ng10_postings.get(g10) {
                    for &doc_idx in postings {
                        *inter_counts.entry(doc_idx).or_insert(0) += 1;
                    }
                }
            }
            let cand_len = ng10.len();
            let mut best_j = 0.0f64;
            let mut best_doc = None;
            for (doc_idx, inter) in inter_counts {
                let union = cand_len + self.rec_ng10_len[doc_idx] - inter;
                if union > 0 {
                    let j = (inter as f64) / (union as f64);
                    if j > best_j {
                        best_j = j;
                        best_doc = Some(doc_idx);
                    }
                }
            }
            if let Some(doc_idx) = best_doc {
                if best_j >= self.jaccard10_threshold {
                    let (suite, mid) = &self.rec_meta[doc_idx];
                    return FirewallVerdict {
                        clean: false,
                        reason: "ngram_10_jaccard_overlap".to_string(),
                        matched_suite: Some(suite.clone()),
                        matched_id: Some(mid.clone()),
                        score: (best_j * 10_000.0).round() / 10_000.0,
                        matched_fragment: Some(format!("jaccard10={best_j:.4}")),
                    };
                }
            }
        }

        // Layer 5: Token-IDF Cosine Similarity paraphrase firewall
        let feats = content_features(&toks, &self.stopwords);
        if feats.len() >= 5 {
            let mut q_weights: Vec<(&str, f64)> = Vec::new();
            let mut sq = 0.0f64;
            for (f, &tf) in &feats {
                if let Some(&idf_v) = self.idf.get(f) {
                    let w = (1.0 + (tf as f64).ln()) * idf_v;
                    sq += w * w;
                    q_weights.push((f.as_str(), w));
                }
            }
            if sq > 0.0 {
                let inv_norm = 1.0 / sq.sqrt();
                let mut dot_scores: HashMap<usize, f64> = HashMap::new();
                for (f, qw) in q_weights {
                    let q_unit = qw * inv_norm;
                    if let Some(postings) = self.tfidf_postings.get(f) {
                        for &(doc_idx, dw) in postings {
                            *dot_scores.entry(doc_idx).or_insert(0.0) += q_unit * dw;
                        }
                    }
                }
                if let Some((best_doc, best_cos)) = dot_scores
                    .into_iter()
                    .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
                {
                    if best_cos >= self.cosine_threshold {
                        let (suite, mid) = &self.rec_meta[best_doc];
                        return FirewallVerdict {
                            clean: false,
                            reason: "tfidf_cosine_paraphrase".to_string(),
                            matched_suite: Some(suite.clone()),
                            matched_id: Some(mid.clone()),
                            score: (best_cos * 10_000.0).round() / 10_000.0,
                            matched_fragment: Some(format!("cosine={best_cos:.4}")),
                        };
                    }
                }
            }
        }

        FirewallVerdict {
            clean: true,
            reason: "clean".to_string(),
            matched_suite: None,
            matched_id: None,
            score: 0.0,
            matched_fragment: None,
        }
    }
}

fn extract_str(v: &Value, keys: &[&str]) -> String {
    for k in keys {
        if let Some(s) = v.get(*k).and_then(Value::as_str) {
            let trimmed = s.trim();
            if !trimmed.is_empty() {
                return trimmed.to_string();
            }
        }
    }
    String::new()
}

/// Load holdout records from a user-supplied file or directory of `.jsonl` / `.json` / `.txt` files.
pub fn load_holdouts_from_dir(dir_or_file: &Path) -> Result<Vec<HoldoutRecord>> {
    let mut files = Vec::new();
    if dir_or_file.is_file() {
        files.push(dir_or_file.to_path_buf());
    } else if dir_or_file.is_dir() {
        for entry in fs::read_dir(dir_or_file)
            .with_context(|| format!("failed to read holdouts dir '{}'", dir_or_file.display()))?
        {
            let p = entry?.path();
            if p.is_file() {
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
                if matches!(ext, "jsonl" | "json" | "txt") {
                    files.push(p);
                }
            }
        }
        files.sort();
    } else {
        anyhow::bail!("holdouts path '{}' does not exist", dir_or_file.display());
    }

    let mut records = Vec::new();
    for path in files {
        let suite = path
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "holdout".to_string());
        let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");

        if ext == "txt" {
            let raw = fs::read_to_string(&path)?;
            for (i, line) in raw.lines().enumerate() {
                let t = line.trim();
                if !t.is_empty() {
                    records.push(HoldoutRecord {
                        suite: suite.clone(),
                        item_id: format!("{suite}_{i}"),
                        text: t.to_string(),
                        title: String::new(),
                        contest_id: String::new(),
                        problem_id: format!("{suite}_{i}"),
                        urls: extract_inline_urls(t),
                    });
                }
            }
            continue;
        }

        let file = File::open(&path)?;
        let reader = BufReader::new(file);
        for (i, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(trimmed) else {
                continue;
            };
            let text = extract_str(
                &v,
                &[
                    "question",
                    "prompt",
                    "problem",
                    "question_content",
                    "problem_statement",
                    "text",
                    "instruction",
                ],
            );
            let title = extract_str(&v, &["title", "question_title"]);
            let item_id = {
                let s = extract_str(&v, &["item_id", "problem_id", "question_id", "instance_id", "id"]);
                if s.is_empty() {
                    format!("{suite}_{i}")
                } else {
                    s
                }
            };
            let contest_id = extract_str(&v, &["contest_id", "document_set_id"]);
            let mut urls = Vec::new();
            let u = extract_str(&v, &["url", "source_url"]);
            if !u.is_empty() {
                urls.push(u);
            }
            if let Some(arr) = v.get("urls").and_then(Value::as_array) {
                for el in arr {
                    if let Some(s) = el.as_str() {
                        urls.push(s.to_string());
                    }
                }
            }
            let full_text = if title.is_empty() {
                text
            } else if text.is_empty() {
                title.clone()
            } else {
                format!("{title}\n{text}")
            };
            if !full_text.is_empty() {
                records.push(HoldoutRecord {
                    suite: extract_str(&v, &["suite"]).chars().collect::<String>().is_empty()
                        .then(|| suite.clone())
                        .unwrap_or_else(|| extract_str(&v, &["suite"])),
                    item_id: item_id.clone(),
                    text: full_text,
                    title,
                    contest_id,
                    problem_id: item_id,
                    urls,
                });
            }
        }
    }
    Ok(records)
}

/// Filter a candidate JSONL file against `holdouts_dir`, writing optional clean output,
/// quarantine log, and JSON audit report.
pub fn run_decontaminate_jsonl(
    input_jsonl: &Path,
    holdouts_dir: &Path,
    output_clean: Option<&Path>,
    quarantine_jsonl: Option<&Path>,
    report_json: Option<&Path>,
    jaccard10: f64,
    cosine: f64,
    cutoff_date: Option<String>,
) -> Result<DecontaminationReport> {
    let holdouts = load_holdouts_from_dir(holdouts_dir)?;
    let fw = ContaminationFirewall::new(holdouts, jaccard10, cosine, cutoff_date.clone());

    let in_file = File::open(input_jsonl)
        .with_context(|| format!("failed to open input '{}'", input_jsonl.display()))?;
    let reader = BufReader::new(in_file);

    let mut clean_writer = match output_clean {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            Some(BufWriter::new(File::create(p)?))
        }
        None => None,
    };
    let mut quar_writer = match quarantine_jsonl {
        Some(p) => {
            if let Some(parent) = p.parent() {
                if !parent.as_os_str().is_empty() {
                    fs::create_dir_all(parent)?;
                }
            }
            Some(BufWriter::new(File::create(p)?))
        }
        None => None,
    };

    let mut scanned = 0usize;
    let mut accepted = 0usize;
    let mut quarantined = 0usize;
    let mut by_reason: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_suite: BTreeMap<String, usize> = BTreeMap::new();

    for line_res in reader.lines() {
        let line = line_res?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        scanned += 1;
        let (text, meta) = match serde_json::from_str::<Value>(trimmed) {
            Ok(v) => {
                let text = extract_str(
                    &v,
                    &[
                        "prompt",
                        "question",
                        "problem",
                        "text",
                        "instruction",
                        "input",
                    ],
                );
                let opt = |keys: &[&str]| {
                    let s = extract_str(&v, keys);
                    if s.is_empty() { None } else { Some(s) }
                };
                let m = CandidateMeta {
                    id: opt(&["id", "source_row_id", "task_id"]),
                    problem_id: opt(&["problem_id", "question_id", "instance_id"]),
                    contest_id: opt(&["contest_id", "document_set_id"]),
                    title: opt(&["title", "question_title"]),
                    url: opt(&["url", "source_url"]),
                    date: opt(&["contest_date", "date", "published_date", "created_at"]),
                };
                (text, Some(m))
            }
            Err(_) => (trimmed.to_string(), None),
        };

        let verdict = fw.check(&text, meta.as_ref());
        if verdict.clean {
            accepted += 1;
            if let Some(ref mut w) = clean_writer {
                writeln!(w, "{trimmed}")?;
            }
        } else {
            quarantined += 1;
            *by_reason.entry(verdict.reason.clone()).or_insert(0) += 1;
            if let Some(ref suite) = verdict.matched_suite {
                *by_suite.entry(suite.clone()).or_insert(0) += 1;
            }
            if let Some(ref mut w) = quar_writer {
                let entry = serde_json::json!({
                    "row_index": scanned,
                    "verdict": verdict,
                });
                writeln!(w, "{}", serde_json::to_string(&entry)?)?;
            }
        }
    }

    if let Some(ref mut w) = clean_writer {
        w.flush()?;
    }
    if let Some(ref mut w) = quar_writer {
        w.flush()?;
    }

    let leakage_rate_pct = if scanned > 0 {
        ((quarantined as f64) * 100.0 / (scanned as f64) * 1000.0).round() / 1000.0
    } else {
        0.0
    };

    let report = DecontaminationReport {
        holdout_items_indexed: fw.indexed_count(),
        holdout_suites: fw.suite_counts,
        scanned,
        accepted,
        quarantined,
        leakage_rate_pct,
        quarantined_by_reason: by_reason,
        quarantined_by_suite: by_suite,
        jaccard10_threshold: jaccard10,
        cosine_threshold: cosine,
        cutoff_date,
    };

    if let Some(rp) = report_json {
        if let Some(parent) = rp.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(rp, serde_json::to_string_pretty(&report)?)?;
    }

    Ok(report)
}
