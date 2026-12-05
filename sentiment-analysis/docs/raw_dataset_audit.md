# VOCX AI — Member 4 (Sentiment Analysis): Final Raw Dataset Audit

**Audit Date**: September 2026  
**Auditor**: Member 4 (Sentiment Analysis Module)  
**Status**: All 6 raw language datasets audited locally without modifying any raw files.

---

## 1. Executive Summary & Cross-Language Comparison Table

| Language | Dataset Name / Identifier | Files Present | Total Raw Rows | Format | Pre-split? | Canonical Classes Present? | Primary Script | Domain | Alignment with Customer Feedback | Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- | :---: |
| **Hindi** | IIT Patna Product Reviews | 3 (1 XML, 1 txt, 1 zip) | 5,418 | XML | No (single file) | Yes (Pos, Neu, Neg) + Conflict | Devanagari | Electronics & gadget product reviews | **High** (Pure customer feedback) | **Verified** |
| **Marathi** | L3Cube-MahaSent-MD | 7 (6 CSV, 1 MD) | 60,864 | CSV | Yes (Train/Val/Test) | Yes (Pos, Neu, Neg; 1:1:1) | Devanagari | Multi-domain (Movies, Tweets, TV, Politics) | **Moderate** (Social media / conversational) | **Verified** |
| **Bengali** | SentNoB (EMNLP 2021) | 4 (3 CSV, 1 MD) | 15,728 | CSV | Yes (Train/Val/Test) | Yes (Pos, Neu, Neg) | Eastern Nagari (Bengali) | Social media comments across 13 topics | **Moderate** (Public user comments) | **Verified** |
| **Telugu** | TEL-NLP / Telugu_Sentiment | 3 (3 CSV) | 35,142 | CSV | Yes (Train/Val/Test) | Yes (Pos, Neu, Neg) | Telugu | Multi-domain news (Sports, Politics, Cinema) | **Moderate** (Journalistic / news discourse) | **Verified** |
| **Tamil** | Tamil_first_ready_for_sentiment | 1 (1 TSV/CSV) | 15,744 | TSV (.csv ext) | No (single file) | **NO** (Pos, Neg present; **Neutral absent**) | Latin (Romanized Tanglish) | YouTube movie trailer comments | **Low** (Informal Tanglish movie comments) | **UNRESOLVED** |
| **English** | Yelp Review Full | 2 (2 Parquet) | 700,000 | Parquet | Yes (Train/Test) | 5-star scale (0–4); maps to 3-class | Latin (English) | Yelp customer reviews (Local business/dining) | **High** (Pure customer feedback) | **Verified (Provisional Mapping)** |

---

## 2. Language-by-Language Deep Dive

### 2.1 Hindi — IIT Patna Product Reviews

- **Local Files**:
  - `data/raw/hindi/ReviewSentimentDataset-SentenceClassification.zip` (262,114 bytes)
  - `data/raw/hindi/extracted/ReviewSentimentDataset-SentenceClassification/ReadMe.txt` (702 bytes)
  - `data/raw/hindi/extracted/ReviewSentimentDataset-SentenceClassification/ReviewSentimentDataset-SentenceClassification.xml` (1,525,252 bytes)
- **Format**: XML (UTF-8 encoded)
- **Record Count**: 5,418 total `<sentence>` elements
- **Field Structure**:
  - Attributes: `id` (identifier), `polarity` (target sentiment)
  - Child element: `<text>` (Hindi sentence text)
- **Raw Label Distribution**:
  - `positive`: 2,290 (42.27%)
  - `neutral`: 2,226 (41.09%)
  - `negative`: 712 (13.14%)
  - `conflict`: 189 (3.49%) — *Aspect-level polarity conflict*
  - `''` (empty string): 1 (0.02%) — *Trailing empty XML element*
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 1 (empty string polarity)
  - Duplicate texts: 0
- **Language & Script**:
  - Genuine Hindi in Devanagari script (U+0900–U+097F).
  - Code-mixing: Negligible.
- **Domain & Customer Feedback Alignment**:
  - Direct customer reviews covering cameras, mobile phones, laptops, and digital appliances.
  - Zero domain mismatch with project objectives.
- **Split Structure**: Single monolithic XML; will require stratified splitting during the preprocessing phase.
- **Canonical Mapping**:
  - `positive` $\rightarrow$ Positive (2)
  - `neutral` $\rightarrow$ Neutral (1)
  - `negative` $\rightarrow$ Negative (0)
  - `conflict` & `''` $\rightarrow$ Exclude from 3-class model.

---

### 2.2 Marathi — L3Cube-MahaSent-MD

- **Local Files**:
  - `data/raw/marathi/MahaSent_All_Train.csv` (11,956,542 bytes, 48,114 rows)
  - `data/raw/marathi/MahaSent_All_Val.csv` (1,471,128 bytes, 6,000 rows)
  - `data/raw/marathi/MahaSent_All_Test.csv` (1,859,158 bytes, 6,750 rows)
  - `data/raw/marathi/MahaSent_MR_Train.csv` (2,844,816 bytes)
  - `data/raw/marathi/MahaSent_MR_Val.csv` (358,368 bytes)
  - `data/raw/marathi/MahaSent_MR_Test.csv` (354,955 bytes)
  - `data/raw/marathi/README.md` (2,685 bytes)
- **Format**: CSV (UTF-8 encoded)
- **Record Count**: 60,864 total across official `MahaSent_All` splits
- **Field Structure**:
  - `'Unnamed: 0'` (integer row index)
  - `'text'` (Marathi sentence)
  - `'label'` (integer sentiment label)
- **Raw Label Distribution**:
  - `-1` (Negative): 20,288 (33.33%)
  - `0` (Neutral): 20,288 (33.33%)
  - `1` (Positive): 20,288 (33.33%)
  - Perfectly balanced (1:1:1) across all splits.
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 0
  - Duplicate texts: 0 in combined `MahaSent_All`
- **Language & Script**:
  - Native Marathi in Devanagari script.
  - Code-mixing: Minor English handles, URLs, and movie titles.
- **Domain & Customer Feedback Alignment**:
  - Multi-domain corpus combining movie reviews, generic social media tweets, conversational TV subtitles (*Friends*), and political tweets.
  - Documented domain limitation: downstream transfer to enterprise customer support must account for colloquial Twitter/dialogue vocabulary.
- **Split Structure**: Pre-partitioned official splits present.
- **Canonical Mapping**:
  - `-1` $\rightarrow$ Negative (0)
  - `0` $\rightarrow$ Neutral (1)
  - `1` $\rightarrow$ Positive (2)

---

### 2.3 Bengali — SentNoB

- **Local Files**:
  - `data/raw/bengali/Train.csv` (2,653,460 bytes, 12,575 rows)
  - `data/raw/bengali/Val.csv` (345,798 bytes, 1,567 rows)
  - `data/raw/bengali/Test.csv` (334,211 bytes, 1,586 rows)
  - `data/raw/bengali/README.md` (872 bytes)
- **Format**: CSV (UTF-8 encoded)
- **Record Count**: 15,728 total records
- **Field Structure**:
  - `'Data'` (Bengali comment text)
  - `'Label'` (integer sentiment label)
- **Raw Label Distribution**:
  - `0` (Neutral): 3,609 (22.95%)
  - `1` (Positive): 6,410 (40.76%)
  - `2` (Negative): 5,709 (36.30%)
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 0
  - Duplicate texts: 0
- **Language & Script**:
  - Native Bengali in Eastern Nagari script (U+0980–U+09FF).
  - Code-mixing: Low (occasional English brand names or slang).
- **Domain & Customer Feedback Alignment**:
  - Public user comments on social media (YouTube, Facebook, newspapers) across 13 diverse topical domains.
  - Documented domain limitation: informal user commentary rather than structured consumer product reviews.
- **Split Structure**: Pre-partitioned official splits present.
- **Canonical Mapping**:
  - `0` $\rightarrow$ Neutral (1)
  - `1` $\rightarrow$ Positive (2)
  - `2` $\rightarrow$ Negative (0)

---

### 2.4 Telugu — TEL-NLP / Telugu_Sentiment

- **Local Files**:
  - `data/raw/telugu/Sentiment_train.csv` (5,943,239 bytes, 24,599 rows)
  - `data/raw/telugu/Sentiment_valid.csv` (848,135 bytes, 3,510 rows)
  - `data/raw/telugu/Sentiment_test.csv` (1,702,905 bytes, 7,033 rows)
- **Format**: CSV (UTF-8 encoded)
- **Record Count**: 35,142 total records
- **Field Structure**:
  - `'Unnamed: 0'` (integer row index)
  - `'Sentence'` (Telugu text)
  - `'Sentiment'` (string sentiment label)
- **Raw Label Distribution**:
  - `neutral`: 18,908 (53.80%)
  - `pos`: 9,488 (27.00%)
  - `neg`: 6,746 (19.20%)
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 0
  - Duplicate texts: 132 (99.62% unique)
- **Language & Script**:
  - Native Telugu script (83.51% of characters, 100% of sentences contain Telugu characters).
  - Code-mixing: Minimal (1.34% of sentences contain Latin acronyms or sports scores).
- **Domain & Customer Feedback Alignment**:
  - Multi-domain news sentences (sports coverage, political announcements, cinema releases, and regional news).
  - Documented domain limitation: journalistic news discourse rather than consumer complaints.
- **Split Structure**: Pre-partitioned official splits present.
- **Canonical Mapping**:
  - `neg` $\rightarrow$ Negative (0)
  - `neutral` $\rightarrow$ Neutral (1)
  - `pos` $\rightarrow$ Positive (2)

---

### 2.5 Tamil — Tamil_first_ready_for_sentiment

- **Local Files**:
  - `data/raw/tamil/Tamil_first_ready_for_sentiment.csv` (1,114,047 bytes, 15,744 rows)
- **Format**: Tab-Separated Values (TSV, despite `.csv` extension; no header line)
- **Record Count**: 15,744 total records
- **Field Structure**:
  - Column 0: `raw_label` (string)
  - Column 1: `text` (string)
- **Raw Label Distribution (5 Classes)**:
  - `Positive`: 10,559 (67.07%)
  - `Negative`: 2,037 (12.94%)
  - `Mixed_feelings`: 1,801 (11.44%)
  - `unknown_state`: 850 (5.40%)
  - `not-Tamil`: 497 (3.16%)
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 0
  - Duplicate texts: 166 (98.95% unique)
- **Language & Script Characteristics**:
  - **Script**: **Predominantly Latin script (Romanized Tamil / Tanglish)**.
  - Latin character ratio: **79.32%** of all characters.
  - Sentences containing Latin: **99.83%** (15,718 / 15,744).
  - Native Tamil Unicode characters (`\u0B80`–`\u0BFF`): Only **0.15%** of characters; only 127 sentences contain any native Tamil characters.
  - Nature: Heavy code-mixing and transliteration (e.g., *"Padam vanthathum 13k dislike pottavaga yellam yea da dislike pannom nu feel pannanum"*).
- **Domain & Customer Feedback Alignment**:
  - YouTube comments under Tamil movie trailers, teasers, and songs.
  - High domain mismatch: informal Tanglish movie fan discourse rather than native-script Tamil customer reviews.
- **Split Structure**: Single unpartitioned file; no train/val/test splits present locally.
- **Annotation & License**: Not verified locally — requires source-level confirmation (no README or metadata file was bundled in the local directory).
- **Critical Class Finding**:
  - **Neutral is ABSENT**: The dataset does NOT contain a `Neutral` label.
  - It contains `Mixed_feelings` (1,801), `unknown_state` (850), and `not-Tamil` (497).
- **Mapping Status**: **UNRESOLVED / REQUIRES PROJECT DECISION** (see Section 3).

---

### 2.6 English — Yelp Review Full

- **Local Files**:
  - `data/raw/english/train-00000-of-00001.parquet` (299,436,850 bytes, 650,000 rows)
  - `data/raw/english/test-00000-of-00001.parquet` (23,515,519 bytes, 50,000 rows)
- **Format**: Apache Parquet (compressed columnar binary format, UTF-8 text)
- **Record Count**: 700,000 total records (Train: 650,000 / Test: 50,000)
- **Field Structure**:
  - `'text'` (review text)
  - `'label'` (integer star rating offset: 0, 1, 2, 3, 4)
- **Raw Label Distribution (5 Star Classes — Perfectly Balanced)**:
  - `0` (1 Star): 140,000 (20.00%)
  - `1` (2 Stars): 140,000 (20.00%)
  - `2` (3 Stars): 140,000 (20.00%)
  - `3` (4 Stars): 140,000 (20.00%)
  - `4` (5 Stars): 140,000 (20.00%)
- **Data Quality**:
  - Missing text: 0
  - Missing labels: 0
  - Duplicate texts: 0
- **Language & Script**: Standard English in Latin orthography.
- **Domain & Customer Feedback Alignment**:
  - Real customer reviews from Yelp across restaurants, local merchants, dentists, automotive repairs, and home services.
  - **Direct 100% alignment** with VOCX AI customer feedback objective.
- **Split Structure**: Official Train (650,000) and Test (50,000) splits present.
- **Annotation & License**: Standard Yelp dataset benchmark. (Not verified locally — requires source-level confirmation for specific redistribution terms).
- **Canonical Mapping (Provisional Project Plan)**:
  - Raw `0`, `1` (1 & 2 stars) $\rightarrow$ Negative (0)
  - Raw `2` (3 stars) $\rightarrow$ Neutral (1)
  - Raw `3`, `4` (4 & 5 stars) $\rightarrow$ Positive (2)
  - *(Note: Raw labels remain untouched in storage; collapsing will be executed during preprocessing).*

---

## 3. Unresolved Issues & Critical Project Decisions

### Issue 1: Tamil Dataset Class Schema Mismatch
- **Observation**: Our project requires a 3-class schema: `Negative (0)`, `Neutral (1)`, and `Positive (2)`.
- **Finding**: The local Tamil dataset has **no Neutral class**. Instead, it has:
  - `Positive`: 10,559
  - `Negative`: 2,037
  - `Mixed_feelings`: 1,801
  - `unknown_state`: 850
  - `not-Tamil`: 497
- **Options for Project Decision**:
  1. *Option A (Heuristic Mapping)*: Treat `unknown_state` (or `unknown_state` + `Mixed_feelings`) as Neutral, and drop `not-Tamil`. *(Risk: linguistic inaccuracy, as mixed feelings are polarity conflicts rather than neutral statements).*
  2. *Option B (3-Class Filtering)*: Keep only `Positive` and `Negative`, leaving Tamil as a binary evaluation slice or acquiring a genuine 3-class native Tamil dataset.
  3. *Option C (Acquire Alternative Tamil Dataset)*: Source an authentic native-script Tamil 3-class dataset (e.g., from DravidianLangTech or IndicNLP) that contains native Tamil script with explicit Positive, Neutral, and Negative classes.
- **Current State**: Kept in raw state; **no silent mapping applied**.

### Issue 2: Tamil Script Discrepancy (Tanglish vs. Native Tamil Script)
- **Observation**: Hindi, Marathi, Bengali, and Telugu datasets are in their respective native Indic scripts (Devanagari, Eastern Nagari, Telugu script).
- **Finding**: The Tamil dataset is **99.83% Romanized (Tanglish)**.
- **Impact**: Multilingual tokenizers (such as IndicBERT, Muril, or XLM-RoBERTa) process native Dravidian scripts and Romanized transliterations through entirely different tokenization pathways. If the project intended to evaluate Tamil script comprehension, this dataset evaluates Tanglish social media text instead.

### Issue 3: English Dataset Scale and Splitting
- **Observation**: English has 700,000 records (323 MB), far exceeding the Indic datasets (which range from 5k to 60k).
- **Plan for Preprocessing**:
  1. A validation split (e.g., 50,000 samples) should be carved out from the 650,000 training set.
  2. For balanced multilingual training, an appropriate subsample of English should be indexed so that English does not overwhelm cross-lingual representation.
