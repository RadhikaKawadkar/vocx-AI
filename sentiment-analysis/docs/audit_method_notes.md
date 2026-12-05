# VOCX AI — Member 4 (Sentiment Analysis): Duplicate-Counting Method & Audit Reconciliation Notes

**Document**: `sentiment-analysis/docs/audit_method_notes.md`  
**Purpose**: Reconcile duplicate count discrepancies between initial verification runs and the aggregated raw audit, and establish the standard deduplication rule for subsequent preprocessing.

---

## 1. Discrepancy Investigation & Root Causes

### 1.1 Hindi (IIT Patna Product Reviews)
- **Earlier Inspection (`inspect_dataset.py`)**: Reported **6 duplicate texts**.
- **Final Audit Script (`audit_all_raw_datasets.py`)**: Computes `sum(c - 1 for c in Counter(valid_texts).values() if c > 1)` on the XML `<text>` nodes, which evaluates to **6 duplicate texts**.
- **Root Cause of Discrepancy**: The appearance of `0` in the audit documentation was a **clerical transcription error** in the markdown report (where `missing_text: 0` was accidentally transcribed into the duplicate text column). The underlying raw dataset contains exactly 6 duplicate review sentences, both verbatim and stripped.

### 1.2 Marathi (L3Cube-MahaSent-MD)
- **Earlier Verification (`verify_marathi.py`)**: Reported **355 duplicate texts**.
- **Final Audit Script (`audit_all_raw_datasets.py`)**: Computes `df_all["text"].duplicated().sum()` on the combined `MahaSent_All` splits (`Train` + `Val` + `Test`), which evaluates to **355 duplicate texts**.
- **Breakdown of Duplicates in Marathi**:
  - `MahaSent_All_Train.csv`: 249 internal duplicates
  - `MahaSent_All_Val.csv`: 4 internal duplicates
  - `MahaSent_All_Test.csv`: 3 internal duplicates
  - Cross-split duplicate overlap (leakage between Train, Val, and Test): 99 duplicate instances
  - Total exact-string duplicates across the combined 60,864 rows: **355**
- **Impact of Whitespace Normalization**:
  - Exact string match: **355** duplicates
  - Stripped match (`.str.strip()`): **447** duplicates
  - This reveals 92 records with identical text differing solely in leading or trailing whitespace.
- **Root Cause of Discrepancy**: Identical to Hindi, the underlying audit script calculated 355, but the summary documentation table erroneously transcribed 0.

---

## 2. Comparison of Duplicate Detection Methods Across Scripts

| Parameter | `inspect_dataset.py` (Hindi) | `verify_marathi.py` (Marathi) | Standardized Target Definition |
| :--- | :--- | :--- | :--- |
| **Mathematical Formula** | `sum(count - 1 for count in Counter(texts).values() if count > 1)` | `Series.duplicated().sum()` | Both are mathematically identical ($N - 1$ surplus occurrences). |
| **Evaluation Scope** | Single XML file (full dataset) | Combined 3 splits (`Train + Val + Test`) | Must report **both** (within-split and across-split). |
| **Whitespace Stripping** | Explicit `.strip()` applied | Raw unstripped string matching | **Mandatory `.strip()`** to catch whitespace variants. |
| **Label Consideration** | Text-only (labels ignored) | Text-only (labels ignored) | Separate: text-only duplicates vs label-contradicting duplicates. |

---

## 3. Standardized Duplicate-Counting Rule for Preprocessing

To ensure research reproducibility and prevent data leakage, the sentiment analysis preprocessing pipeline will enforce the following standardized rules:

1. **Text Normalization Rule**:
   - Every text field will have leading and trailing whitespace stripped (`text.astype(str).str.strip()`) before duplicate evaluation.
   - Empty/whitespace-only strings are treated as missing text, not duplicates.

2. **Cross-Split Leakage Prevention Rule (Global Deduplication)**:
   - For datasets with existing splits (Marathi, Bengali, Telugu, English), any text appearing in the Test or Validation set that also appears in the Training set will be flagged as **cross-split leakage**.
   - Test and Validation sets must remain untouched benchmarks; redundant duplicate entries occurring in the Training set will be purged during preprocessing.

3. **Label Consistency Rule (Contradiction Check)**:
   - Duplicates with identical sentiment labels (redundant samples) are deduplicated by retaining the first occurrence.
   - Duplicates with conflicting sentiment labels (e.g., identical sentence labeled Positive in one row and Negative in another) must be explicitly filtered out as annotation contradictions.

---

## 4. Verified Duplicate Baseline Across All 6 Raw Datasets

| Language | Raw Split Scope | Exact Verbatim Duplicates | Whitespace-Stripped Duplicates | Cross-Split Overlap Instances |
| :--- | :--- | :---: | :---: | :---: |
| **Hindi** | Single XML (5,418 rows) | **6** | **6** | N/A (single unpartitioned file) |
| **Marathi** | Combined MahaSent_All (60,864 rows) | **355** | **447** | 99 |
| **Bengali** | Combined SentNoB (15,728 rows) | **859** | **2,126** | 307 |
| **Telugu** | Combined TEL-NLP (35,142 rows) | **132** | **142** | 61 |
| **Tamil** | Single TSV (15,744 rows) | **166** | **166** | N/A (single unpartitioned file) |
| **English** | Combined Yelp (700,000 rows) | **0** | **0** | 0 |
