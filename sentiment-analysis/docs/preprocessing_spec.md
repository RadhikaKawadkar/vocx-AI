# Sentiment Analysis — Preprocessing Specification

**Document ID**: PREP-SPEC-001  
**Author**: Member 4 — Sentiment Analysis  
**Status**: APPROVED FOR PREPROCESSING DESIGN — IMPLEMENTATION PENDING FINAL CORRECTIONS  
**Version**: 1.0  
**Date**: September 2026  
**Phase**: Pre-Preprocessing (Design / Documentation)

> **Scope**: This document specifies how the six verified raw sentiment datasets will be transformed into a single, consistent, standardized dataset suitable for classical and Transformer-based multilingual sentiment classification. No raw files are modified by this document or by any action taken before preprocessing is explicitly started.

---

## 1. Purpose and Scope

### 1.1 Purpose

This specification originally described the earlier multilingual sentiment pipeline for six language datasets. That historical design has been superseded for the confirmed production architecture.

The active production requirement for Member 4 is an English-only sentiment classifier that consumes translated English text from the upstream translation stage. The output dataset therefore follows the verified English Yelp split and the canonical 3-class sentiment schema.

The historical multilingual pipeline remains in the repository as an experiment and must be preserved in place, but it is no longer the production path. The output dataset for the active pipeline will be used to:
- Train the English TF-IDF classical baseline.
- Train the English RoBERTa-base transformer model.
- Evaluate the production English sentiment model with the verified Yelp split.

The previous multilingual MuRIL / IndicBERT experiment is retained as a documented superseded experiment and is not deleted.

### 1.2 Scope

This specification covers:
- All six verified Member 4 raw datasets: Hindi, Marathi, Bengali, Telugu, Tamil, English.
- All label mapping, text normalization, deduplication, split-strategy, and balancing decisions.
- Output directory structure and output schema.
- Quality control (QC) gates that must pass before model training begins.

This specification explicitly does **NOT** cover:
- Feature extraction (TF-IDF, embeddings).
- Model architecture or hyperparameter choices.
- Evaluation metrics or reporting.
- Final balancing ratios (deferred — see Section 8 and 9).

### 1.3 Pre-Conditions

Before preprocessing begins, all of the following must be true:
1. All six raw datasets are present and unmodified in `sentiment-analysis/data/raw/`.
2. The audit documented in `docs/raw_dataset_audit.md` has been reviewed and accepted.
3. All label mappings documented in `docs/label_schema.md` and this specification are confirmed.
4. DECISION-002 (`docs/DECISIONS_sentiment.md`) is accepted for Tamil.

---

## 2. Raw Datasets

| # | Language | Dataset Identity | Raw Format | Label Field | Text Field | Split Structure |
| :---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | Hindi | IITP Product Reviews | **XML**, UTF-8 | `polarity` attribute | `<text>` element | **Single unsplit file** |
| 2 | Marathi | L3Cube-MahaSent-MD | CSV, UTF-8 | `label` | `text` | **Official Train / Val / Test** (48,114 / 6,000 / 6,750) |
| 3 | Bengali | SentNoB (EMNLP Findings 2021) | CSV, UTF-8 | `Label` | `Data` | Official `Train.csv`, `Val.csv`, `Test.csv` |
| 4 | Telugu | Telugu_Sentiment / TEL-NLP | CSV, UTF-8 | `Sentiment` | `Sentence` | Official `train.csv`, `valid.csv`, `test.csv` |
| 5 | Tamil | TamilSentiMix / DravidianCodeMix | **TSV**, UTF-8, no header | column index 0 | column index 1 | **Single unsplit file** |
| 6 | English | Yelp Review Full | Parquet, UTF-8 | `label` | `text` | **Official train + test only**: `train-00000-of-00001.parquet` (650,000 rows), `test-00000-of-00001.parquet` (50,000 rows). **No official validation split.** |

### 2.1 Raw Label Representations (per dataset)

- **Hindi**: string labels — `positive`, `neutral`, `negative`, `conflict` (parsed from XML `polarity` attribute)
- **Marathi**: integer labels — `-1`, `0`, `1`
- **Bengali**: integer labels — `0`, `1`, `2`
- **Telugu**: string labels — `neg`, `neutral`, `pos`
- **Tamil**: string labels — `Positive`, `Negative`, `unknown_state`, `Mixed_feelings`, `not-Tamil`
- **English**: integer labels — `1`, `2`, `3`, `4`, `5` (star ratings stored as `label` column in Parquet)

---

## 3. Canonical Output Schema

Every standardized record in the output dataset must conform to exactly the following schema:

| Field | Type | Description |
| :--- | :--- | :--- |
| `text` | `str` | Normalized sentiment-bearing text. Must be non-empty after normalization. |
| `language` | `str` | ISO 639-1 language code: `hi`, `mr`, `bn`, `te`, `ta`, `en` |
| `sentiment` | `int` | Canonical sentiment label: `0` (Negative), `1` (Neutral), `2` (Positive) |
| `source_dataset` | `str` | Human-readable dataset identifier string (see Section 3.1) |
| `source_split` | `str` | Original split the record came from: `train`, `val`, `test`, or `unsplit` |

### 3.1 `source_dataset` Identifier Values

| Language | `source_dataset` value |
| :--- | :--- |
| Hindi | `iitp_product_reviews` |
| Marathi | `l3cube_mahasent_md` |
| Bengali | `sentnob` |
| Telugu | `tel_nlp_telugu_sentiment` |
| Tamil | `tamilsentimix_dravidiancodemix` |
| English | `yelp_review_full` |

### 3.2 `source_split` Values

- `train` — record originated from the dataset's official training split.
- `val` — record originated from the dataset's official validation split.
- `test` — record originated from the dataset's official test split.
- `unsplit` — record originated from a dataset that has no official splits (Hindi, Marathi, Tamil). These records are subsequently split by this pipeline using stratified random sampling.

### 3.3 Output File Format

The standardized output dataset will be written as **UTF-8 CSV** with a header row. Parquet output may be added as a secondary format for large splits, but CSV is the primary standard.

---

## 4. Canonical Sentiment Mapping

The following complete mapping table governs all label transformations. This is the authoritative reference; any code must implement this table exactly.

| Language | Raw Source Label | Canonical Action | Canonical Label | Canonical Integer |
| :--- | :---: | :---: | :---: | :---: |
| **Hindi** | `positive` | Include | Positive | **2** |
| **Hindi** | `neutral` | Include | Neutral | **1** |
| **Hindi** | `negative` | Include | Negative | **0** |
| **Hindi** | `conflict` | **EXCLUDE** | — | — |
| **Hindi** | *(empty / malformed)* | **EXCLUDE** | — | — |
| **Marathi** | `1` | Include | Positive | **2** |
| **Marathi** | `0` | Include | Neutral | **1** |
| **Marathi** | `-1` | Include | Negative | **0** |
| **Bengali** | `1` | Include | Positive | **2** |
| **Bengali** | `0` | Include | Neutral | **1** |
| **Bengali** | `2` | Include | Negative | **0** |
| **Telugu** | `pos` | Include | Positive | **2** |
| **Telugu** | `neutral` | Include | Neutral | **1** |
| **Telugu** | `neg` | Include | Negative | **0** |
| **Tamil** | `Positive` | Include | Positive | **2** |
| **Tamil** | `unknown_state` | Include (= source Neutral; see DECISION-002) | Neutral | **1** |
| **Tamil** | `Negative` | Include | Negative | **0** |
| **Tamil** | `Mixed_feelings` | **EXCLUDE** | — | — |
| **Tamil** | `not-Tamil` | **EXCLUDE** | — | — |
| **English** | `4`, `5` (stars) | Include | Positive | **2** |
| **English** | `3` (stars) | Include | Neutral | **1** |
| **English** | `1`, `2` (stars) | Include | Negative | **0** |

> **Note (English)**: The original 1-5 star labels are preserved untouched in the raw Parquet files. The 5-to-3 class mapping is applied as a preprocessing transformation only in the derived output. The raw files are never modified.

> **Note (Tamil)**: The `unknown_state` to Neutral mapping is not heuristic. It reflects the DravidianCodeMix annotation framework definition of neutral sentiment as text with no explicit or implicit emotional indicator. See `docs/DECISIONS_sentiment.md`, DECISION-002.

---

## 5. Text Normalization Policy

### 5.1 Design Principle

The guiding principle for text normalization is **conservative normalization**: apply only the minimum changes needed to ensure consistent encoding, prevent duplication artifacts from whitespace, and remove obvious structural noise — without destroying any sentiment-bearing linguistic content.

> WARNING: Do NOT apply aggressive cleaning (e.g., stopword removal, stemming, punctuation stripping, or lowercasing) at the preprocessing stage. Such transformations belong in feature engineering and are model-specific decisions.

### 5.2 Normalization Rules

| Aspect | Rule |
| :--- | :--- |
| **Unicode normalization** | Apply NFC (Canonical Decomposition followed by Canonical Composition) to all text fields. This ensures consistent representation of multi-codepoint characters (especially important for Devanagari, Bengali, and Telugu scripts). Do not apply NFKC or any compatibility decomposition. |
| **Leading / trailing whitespace** | Strip from every record's `text` field unconditionally. |
| **Repeated interior whitespace** | Collapse all interior runs of whitespace (tabs, multiple spaces, non-breaking spaces) to a single ASCII space. |
| **Newlines within text** | Replace `\n`, `\r\n`, and `\r` with a single space. |
| **URLs** | Replace any URL matching `https?://\S+` or `www\.\S+` with the token `[URL]`. URLs carry no sentiment signal and degrade vocabulary generalization. |
| **HTML entities and tags** | Decode HTML entities (e.g., `&amp;` to `&`). Strip residual HTML tags (e.g., `<br>`, `<p>`). |
| **Emojis** | **Preserve**. Emojis are strong sentiment carriers in social-media text (especially Bengali, Tamil, English Yelp). Do not remove or replace. |
| **Punctuation** | **Preserve**. Punctuation (exclamation marks, question marks, ellipses) carries sentiment signal. Do not strip. |
| **Latin-script words in Indic text (code-mixing)** | **Preserve**. Code-mixed words are intentional and linguistically meaningful. Do not transliterate, remove, or replace. |
| **Indic script characters** | **Preserve fully**. Do not normalize away Indic-specific characters, vowel signs, nuktas, visargas, or chandrabindu. |
| **Case normalization (lowercasing)** | **Do NOT apply**. Case normalization belongs in feature engineering, not preprocessing. |
| **Numbers and digits** | **Preserve**. Do not replace numerals with `[NUM]` tokens at this stage. |
| **Empty text after normalization** | Any record whose `text` field becomes empty after all normalization steps must be **excluded** and logged. |

### 5.3 Normalization Is NOT Applied To

- The `language` field.
- The `sentiment` (canonical integer) field.
- The `source_dataset` field.
- The `source_split` field.
- Any raw file.

---

## 6. Duplicate Handling

### 6.1 Definitions

| Term | Definition |
| :--- | :--- |
| **Exact duplicate** | Two records with character-for-character identical `text` values before any normalization. |
| **Normalized duplicate** | Two records whose `text` values are identical after applying the safe normalization rules in Section 5. |
| **Cross-split duplicate** | A record whose normalized `text` appears in more than one of `train`, `val`, or `test` splits. |
| **Label-conflicting duplicate** | Two records with identical normalized `text` but different `sentiment` values. |

### 6.2 Handling Rules

| Duplicate Type | Rule |
| :--- | :--- |
| **Exact / Normalized same-split duplicate** | Keep first occurrence; discard subsequent duplicates. Log count of discarded records per language and split. |
| **Cross-split duplicate (same language)** | Remove the duplicate from the higher-priority split: if a record appears in both `train` and `test`, remove it from `train` (test integrity takes priority). If it appears in both `train` and `val`, remove it from `train`. If it appears in both `val` and `test`, remove it from `val`. Log all removals. |
| **Label-conflicting duplicate** | Exclude **all** instances of the conflicting text. Do not arbitrarily choose one label. Log excluded texts and counts. |

### 6.3 Order of Operations

> **IMPORTANT — Logic rationale**: Label-conflict detection MUST occur BEFORE ordinary duplicate removal. If ordinary duplicate removal were applied first, conflicting annotations across identical text instances would be silently collapsed into a single surviving record, permanently hiding annotation contradictions and corrupting ground-truth label integrity. Furthermore, deduplication within each split must be completed before cross-split checks so that cross-split duplicates are evaluated and resolved strictly according to split hierarchy (`test` > `val` > `train`).

Deduplication must be performed in this exact order:

1. **Apply safe text normalization** (Section 5) to all records.
2. **Group records by normalized text** across all relevant records within the language.
3. **Detect label conflicts first**:
   - If identical normalized text has different sentiment labels, **exclude ALL instances** of that text and log the conflict (text, conflicting labels, count).
4. **After conflict removal, deduplicate within each split**:
   - Same normalized text + same label → **keep one record**. Log count of discarded same-label duplicates per split.
5. **Then check cross-split duplicates**:
   - `test` has priority over `val`
   - `val` has priority over `train`
   - Remove lower-priority copies so that test integrity is strictly preserved.
6. **Log all removals by language and split** before proceeding to subsequent processing steps.

### 6.4 Known Audit Baselines

These counts (from `docs/raw_dataset_audit.md`) must be compared against deduplication output as a sanity check:

| Language | Within-split dups (normalized) | Cross-split leakage |
| :--- | :---: | :---: |
| Hindi | 6 | N/A (unsplit) |
| Marathi | 447 | 99 |
| Bengali | 2,126 | 307 |
| Telugu | 142 | 61 |
| Tamil | 166 | N/A (unsplit) |
| English | 0 | 0 |

---

## 7. Split Strategy

### 7.1 Principle

Preserve official dataset splits wherever they exist. Create new stratified splits only for datasets that have no official splits (Hindi, Tamil), and create a validation split from the training data for English (which has no official validation file).

### 7.2 Datasets WITH Official Splits

| Language | Official Files | Split Action |
| :--- | :--- | :--- |
| **Marathi** | `train.csv` (48,114), `val.csv` (6,000), `test.csv` (6,750) | Use official splits as-is; apply deduplication and cross-split leakage removal. |
| **Bengali** | `Train.csv`, `Val.csv`, `Test.csv` | Use official splits as-is; apply deduplication and cross-split leakage removal. |
| **Telugu** | `train.csv`, `valid.csv`, `test.csv` | Use official splits as-is; apply deduplication and cross-split leakage removal. |
| **English** | `train-00000-of-00001.parquet` (650,000 rows), `test-00000-of-00001.parquet` (50,000 rows) | See Section 7.3b — validation set must be carved from training data. |

### 7.3 Datasets WITHOUT Official Splits (Unsplit)

**Hindi and Tamil** have no official train/val/test splits. For these, apply the following:

- **Method**: Stratified random split, stratifying by `sentiment` (canonical integer label) to preserve class distribution.
- **Proposed split ratios**: 80% train / 10% val / 10% test.
- **Random seed**: Fixed at `SEED = 42` (see Section 13).
- **`source_split` field**: Set to `unsplit` before splitting; after splitting, update to `train`, `val`, or `test` accordingly in the output records.

> PROVISIONAL: The exact split ratios (80/10/10) are provisional and will be confirmed after standardized counts are available, particularly for Tamil where usable rows after exclusion are only 13,446 (with a small Neutral class of 850). If 10% test yields too few Neutral test samples, the split ratios may be adjusted to 70/15/15 or similar.

### 7.3b English Validation Strategy

Yelp Review Full provides **no official validation split**. The two local files are:
- `train-00000-of-00001.parquet` — 650,000 rows (official training data)
- `test-00000-of-00001.parquet` — 50,000 rows (official test data, must remain untouched)

The following rules apply:

1. **The official Yelp test file (`test-00000-of-00001.parquet`) must remain completely untouched** and must never be used to inform any preprocessing or modeling decision until final evaluation.
2. **A validation split will be carved from the English training data only**, using stratified random sampling by canonical sentiment label.
3. **The exact validation ratio** (e.g., 10% of 650,000 = 65,000 rows) is **PROVISIONAL** — it will be decided during implementation after language-balancing counts are known. It is not appropriate to hold out 65,000 rows for validation if the training data will be capped to e.g. 30,000 rows; the validation fraction must be computed on the post-cap size.
4. Records used in the English validation split are removed from the English training pool before subsampling (Section 9) is applied.
5. The `source_split` field for the carved-out English validation rows will be set to `val`.

### 7.4 Cross-Split Leakage Prevention

After all splits are defined (official and newly created):
1. Compute the normalized `text` for every record across all splits within each language.
2. Identify any normalized text present in both `train` and (`val` or `test`).
3. Remove from `train` (test and val take priority; they must remain unseen).
4. Log all removals.
5. Verify: the intersection of normalized train texts and test texts must be empty before proceeding.

### 7.5 Cross-Language Leakage

No cross-language deduplication is performed. It is extremely unlikely that identical text appears in two different language datasets; the risk is negligible.

---

## 8. Class Imbalance Policy

### 8.1 Design Principle

Do not pre-emptively apply any balancing strategy. First, measure the actual post-normalization, post-deduplication class distribution. Then decide the strategy using data.

### 8.2 Measurement Step (Required Before Balancing)

After normalization and deduplication, produce and log the following table for each language:

```
Language | Split | Negative (0) | Neutral (1) | Positive (2) | Total | Imbalance Ratio
```

The **imbalance ratio** is defined as `max_class_count / min_class_count`.

### 8.3 Known Anticipated Imbalance

Based on audit findings, Tamil is the most severely imbalanced language after exclusions:
- Positive: 10,559 | Negative: 2,037 | Neutral: 850
- Imbalance ratio approximately 12.4:1

### 8.4 Balancing Decision Rule

> PROVISIONAL — requires data-driven decision after standardized dataset inspection.

Candidate strategies: random oversampling of minority classes (training split only), class-weighted loss during model training, or a combination. The chosen strategy will be recorded in `docs/DECISIONS_sentiment.md` before implementation.

Balancing must **only ever be applied to the training split**. Validation and test splits must remain unmodified.

---

## 9. Language Balancing Policy

### 9.1 Problem Statement

The English Yelp dataset contains approximately **700,000 records** across train/val/test. The five Indic language datasets range from approximately 5,000 to 16,000 records each. Without language-level balancing, English will constitute greater than 95% of the joint training set.

### 9.2 Measurement Step (Required Before Capping)

After normalization and deduplication, produce and log the following table:

```
Language | train_count | val_count | test_count | total_count
```

### 9.3 English Subsampling Policy

English training data will be **subsampled (capped)** to a maximum count that is proportionally consistent with the Indic language dataset sizes.

> PROVISIONAL — requires data-driven decision after standardized counts are available.

Candidate cap strategies:
- **Fixed cap**: set English training to N rows, with stratified sampling by canonical label.
- **Proportional cap**: set English training to K multiplied by mean Indic train sizes for some multiplier K.
- **Equal-language cap**: cap every language's training set to the same count (the smallest Indic language's training size).

The chosen strategy will be documented in `docs/DECISIONS_sentiment.md` before implementation.

### 9.4 Sampling Method

All subsampling must be:
- Stratified by canonical sentiment label.
- Reproducible (fixed `SEED = 42`).
- Applied only to the derived processed files; raw files remain untouched.

---

## 10. Domain Differences

All six datasets were collected from different domains and text styles. This is a documented structural limitation.

| Language | Primary Domain / Text Style | Script |
| :--- | :--- | :--- |
| **Hindi** | Product and customer reviews | Devanagari |
| **Marathi** | Multi-domain (news, product reviews, social media) | Devanagari |
| **Bengali** | Social media, user comments | Bengali script |
| **Telugu** | News commentary, public discourse | Telugu script |
| **Tamil** | YouTube movie trailer comments, Tanglish social media | Latin (Romanized) |
| **English** | Yelp restaurant/business customer reviews | Latin |

### 10.1 Implications

- Cross-lingual transfer experiments may be confounded by domain differences in addition to language differences.
- Tamil is the most domain-divergent: both its language register (Tanglish, informal) and script (Latin) differ from the other Indic datasets.
- All evaluation reports must explicitly state this domain imbalance as a project limitation.
- Per-language evaluation metrics must be reported separately; aggregated multilingual metrics alone are insufficient.

---

## 11. Raw-Data Integrity

The following constraints are non-negotiable and absolute:

1. **Read-only raw files**: All six raw dataset directories under `sentiment-analysis/data/raw/` are read-only. The preprocessing pipeline must open raw files in read mode only and must never write to them.
2. **No in-place modification**: No raw CSV, TSV, or Parquet file is to be overwritten, appended to, or renamed.
3. **All transformations in derived files**: Every transformation produces new files in `data/processed/`. Raw files remain as audit-verified originals.
4. **Verification**: Before and after preprocessing, SHA-256 hashes of all raw files should be recorded and compared to confirm no accidental modification.

---

## 12. Output Directories

### 12.1 Proposed Directory Structure

```
sentiment-analysis/
├── data/
│   ├── raw/                        <- READ-ONLY (existing, audit-verified)
│   │   ├── hindi/
│   │   ├── marathi/
│   │   ├── bengali/
│   │   ├── telugu/
│   │   ├── tamil/
│   │   └── english/
│   └── processed/                  <- TO BE CREATED during preprocessing
│       ├── per_language/           <- Standardized, deduplicated, mapped, per-language splits
│       │   ├── hindi_train.csv
│       │   ├── hindi_val.csv
│       │   ├── hindi_test.csv
│       │   ├── marathi_train.csv
│       │   ├── ... (etc for all six languages)
│       ├── combined/               <- Merged multilingual dataset
│       │   ├── combined_train.csv
│       │   ├── combined_val.csv
│       │   └── combined_test.csv
│       └── logs/                   <- Row-count logs, dedup logs, hash logs
│           ├── preprocessing_run.log
│           └── row_counts.csv
```

> IMPORTANT: The `processed/` directory and all its contents do not yet exist. They will only be created when preprocessing code is explicitly started as a separate phase. This specification does not create them.

### 12.2 File Naming Convention

- All processed filenames: `{language}_{split}.csv` (e.g., `hindi_train.csv`, `telugu_test.csv`).
- Combined filenames: `combined_{split}.csv`.
- All filenames lowercase, underscores, no spaces.

---

## 13. Reproducibility

All preprocessing must be fully reproducible:

| Requirement | Specification |
| :--- | :--- |
| **Random seed** | All random operations (splitting, sampling) use `SEED = 42` (configurable via a top-level config variable). |
| **Configuration-driven** | All key parameters (split ratios, seed, output paths, language-cap values) are defined in a single configuration section at the top of the preprocessing script. |
| **Dataset version recording** | The preprocessing log must record: for each raw file, its filename, path, and SHA-256 hash at the time preprocessing is run. |
| **Row count logging** | Log row counts before and after every major transformation step: raw read, after label mapping, after text normalization, after deduplication, after splitting, after subsampling, final output. |
| **Mapping rules saved** | The canonical mapping table (Section 4) must be embedded in the preprocessing code as an explicit Python dictionary, not derived or inferred at runtime. |
| **Deterministic sort** | Before any split or sample, records should be sorted by a stable key to ensure identical output across runs with the same seed. |

---

## 14. Data Leakage Prevention

The following rules must be enforced throughout preprocessing:

1. **Raw files are immutable**: No preprocessing step may write to any raw file (Section 11).
2. **Train-test leakage within a language**: After all splits are assigned, `train_texts intersection test_texts` and `train_texts intersection val_texts` must both be empty (verified programmatically and logged).
3. **Official test splits must remain pristine**: For Bengali, Telugu, and English, the official test splits must not be modified in any way that could expose test labels to training decisions.
4. **No test-label-driven decisions**: Class balancing strategy, subsampling caps, and split ratios must be chosen based only on training and validation data or on published dataset metadata — never on test-set statistics.
5. **No cross-language contamination at preprocessing stage**: Language identity (`language` field) must be set correctly and independently for each dataset.

---

## 15. Quality-Control Checklist

The following checklist must fully pass before model training is authorized to begin. Each item must be verified programmatically and logged:

- [ ] **All six languages represented**: Combined train/val/test contain records for all of `hi`, `mr`, `bn`, `te`, `ta`, `en`.
- [ ] **No missing text**: Every record's `text` field is non-empty (after normalization).
- [ ] **No missing labels**: Every record's `sentiment` field is one of `{0, 1, 2}`.
- [ ] **No excluded raw labels remain**: No record contains a raw source label that should have been excluded (e.g., `conflict`, `Mixed_feelings`, `not-Tamil`).
- [ ] **Canonical labels only**: All `sentiment` values in the output are exactly integers `0`, `1`, or `2`. No floats, strings, or NaN values.
- [ ] **No unintended within-split duplicates**: For each language and split, the count of normalized-duplicate texts is zero.
- [ ] **No cross-split leakage**: For each language, `train texts intersection test texts` is empty and `train texts intersection val texts` is empty.
- [ ] **Source dataset field populated**: Every record has a non-empty `source_dataset` value matching an entry in Section 3.1.
- [ ] **Source split field populated**: Every record has a `source_split` value in `{train, val, test}` (not `unsplit`).
- [ ] **Class counts recorded**: A row-count table by language x split x sentiment class has been logged and reviewed.
- [ ] **Language counts recorded**: A row-count table by language has been logged and reviewed.
- [ ] **Output schema consistent across languages**: All six language outputs have identical column names and types: `text (str)`, `language (str)`, `sentiment (int)`, `source_dataset (str)`, `source_split (str)`.
- [ ] **Raw file hashes match**: SHA-256 hashes of all raw files match the pre-preprocessing baseline (no raw file was accidentally modified).
- [ ] **Preprocessing log saved**: `data/processed/logs/preprocessing_run.log` exists and records all transformation step row counts.

---

## 16. What This Specification Intentionally Does NOT Decide Yet

The following items are explicitly deferred. They are marked as PROVISIONAL and will be decided in a separate decision document entry (`docs/DECISIONS_sentiment.md`) once standardized post-preprocessing counts are available:

| Provisional Item | Reason for Deferral |
| :--- | :--- |
| **Exact language cap / subsampling count for English** | Requires post-standardization row counts for all six languages to choose a principled cap. |
| **Exact class balancing ratio / oversampling multiplier** | Requires post-deduplication per-class counts, especially for Tamil (Neutral class is small). |
| **Exact class-weighting strategy (oversampling vs. loss weights vs. combined)** | Requires seeing actual imbalance ratios after deduplication. |
| **Exact split ratios for unsplit datasets (Hindi, Marathi, Tamil)** | 80/10/10 is proposed but may need adjustment for Tamil if Neutral test sample size is too small. |
| **Final classical baseline classifier** | Separate model design decision. |
| **Final Transformer architecture and checkpoint** | Separate model design decision. |
| **Hyperparameters** | Separate training design decision. |
| **Whether English val/test should also be capped** | Depends on final counts; separate decision. |

---

## Appendix A: Key File References

| Document | Path |
| :--- | :--- |
| Raw Dataset Audit | `docs/raw_dataset_audit.md` |
| Label Schema | `docs/label_schema.md` |
| Decision Log | `docs/DECISIONS_sentiment.md` |
| Audit Method Notes | `docs/audit_method_notes.md` |
| This Specification | `docs/preprocessing_spec.md` |

---

*End of PREP-SPEC-001*
