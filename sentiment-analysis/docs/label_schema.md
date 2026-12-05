# Sentiment Label Schema & Mapping Specification

## 1. Canonical Project Sentiment Schema

For the VOCX AI Sentiment Analysis module, all language pipelines converge to a standard 3-class classification schema:

| Integer ID | Canonical Label | Description |
| :---: | :---: | :--- |
| **0** | **Negative** | Expresses dissatisfaction, complaints, performance regressions, bugs, or criticism. |
| **1** | **Neutral** | Factual statements, objective feature descriptions, inquiries, or statements without polarity. |
| **2** | **Positive** | Expresses satisfaction, appreciation, feature praise, or recommendation. |

---

## 2. Hindi — IITP Product Reviews

Based on the raw data inspection of `ReviewSentimentDataset-SentenceClassification.xml`, the following mapping rules are defined:

| Raw Source Label (`polarity`) | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
| :--- | :---: | :---: | :---: | :---: |
| `positive` | 2,290 | **Include** | Positive | `2` |
| `neutral` | 2,226 | **Include** | Neutral | `1` |
| `negative` | 712 | **Include** | Negative | `0` |
| `conflict` | 189 | **Exclude** | — | — |
| `''` (empty string) | 1 | **Exclude** | — | — |

### Rationale and Exclusions
- **Why Three Primary Classes Are Kept**: `Negative`, `Neutral`, and `Positive` represent the core operational sentiment states required for customer feedback intelligence and escalation triggers.
- **Why `conflict` Is Excluded**: Annotations with mixed aspect sentiment (both positive and negative aspects in one sentence) introduce noise and boundary degradation when forced into a single 3-class sentence-level classifier. These are deferred to Aspect-Based Sentiment Analysis (ABSA).
- **Why Malformed Empty Records Are Excluded**: 1 trailing XML tag `<sentence id="" polarity=""/>` lacks text and label signal and is omitted.
- **Integrity**: The original raw XML dataset remains untouched.

---

## 3. Marathi — L3Cube-MahaSent-MD

Based on the raw data acquisition and verification of the official L3Cube-MahaSent-MD dataset (`MahaSent_All_Train.csv`, `MahaSent_All_Val.csv`, `MahaSent_All_Test.csv`), the following mapping rules are defined:

| Raw Source Label (`label`) | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
| :---: | :---: | :---: | :---: | :---: |
| **`-1`** | 20,288 | **Include** | Negative | **`0`** |
| **`0`** | 20,288 | **Include** | Neutral | **`1`** |
| **`1`** | 20,288 | **Include** | Positive | **`2`** |

### Mapping Details & Characteristics
- **Exact Raw-to-Canonical Mapping**:
  - Raw label **`-1`** $\rightarrow$ **Negative** $\rightarrow$ Canonical ID **`0`**
  - Raw label **`0`** $\rightarrow$ **Neutral** $\rightarrow$ Canonical ID **`1`**
  - Raw label **`1`** $\rightarrow$ **Positive** $\rightarrow$ Canonical ID **`2`**
- **Presence of Required Classes**: All three required sentiment classes (`Positive`, `Negative`, `Neutral`) are present and perfectly balanced (1:1:1 ratio across all splits).
- **No Conflict Class**: The Marathi dataset does not contain a `conflict` or mixed category; all samples are strictly partitioned among the three primary polarities.
- **Dataset Size**: Contains **60,864 records** in total across the official splits:
  - Training (`MahaSent_All_Train.csv`): 48,114 records (16,038 per class)
  - Validation (`MahaSent_All_Val.csv`): 6,000 records (2,000 per class)
  - Test (`MahaSent_All_Test.csv`): 6,750 records (2,250 per class)
- **Source-Specific Mapping**: This mapping is explicitly defined for the L3Cube-MahaSent-MD numeric schema and must not be conflated with other language label conventions.
- **Dataset Integrity**: All original raw CSV files remain untouched and preserved in `sentiment-analysis/data/raw/marathi/`.

### Known Project Limitation: Multi-Domain vs. Pure Customer Feedback
- **Multi-Domain Composition**: L3Cube-MahaSent-MD spans four distinct domains (15,000 sentences each):
  1. *Movie Reviews* (scraped from web entertainment portals)
  2. *Generic Tweets* (social media reactions across general topics)
  3. *Subtitles* (conversational TV show subtitles translated from *Friends*)
  4. *Political Tweets* (political discussions from the original MahaSent corpus)
- **Domain Mismatch Limitation**: Because the corpus is multi-domain rather than purely consumer/enterprise product feedback, downstream cross-lingual evaluation and transfer learning should account for domain shifts (e.g., informal political/conversational vocabulary vs. product bug/support reports). This domain mismatch is a documented project limitation.

---

## 4. Bengali — SentNoB

Based on the raw data acquisition and verification of the official SentNoB dataset (`Train.csv`, `Val.csv`, `Test.csv`), the following mapping rules are defined:

| Raw Source Label (`Label`) | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
| :---: | :---: | :---: | :---: | :---: |
| **`0`** | 3,609 | **Include** | Neutral | **`1`** |
| **`1`** | 6,410 | **Include** | Positive | **`2`** |
| **`2`** | 5,709 | **Include** | Negative | **`0`** |

### Mapping Details & Characteristics
- **Exact Raw-to-Canonical Mapping**:
  - Raw label **`0`** $\rightarrow$ **Neutral**  $\rightarrow$ Canonical ID **`1`**
  - Raw label **`1`** $\rightarrow$ **Positive** $\rightarrow$ Canonical ID **`2`**
  - Raw label **`2`** $\rightarrow$ **Negative** $\rightarrow$ Canonical ID **`0`**
- **Dataset Identity**: SentNoB (*Sentiment Analysis in Noisy Bangla Texts*), published in *Findings of EMNLP 2021*.
- **Total Records**: **15,728 records** across the official splits:
  - Training (`Train.csv`): 12,575 records
  - Validation (`Val.csv`): 1,567 records
  - Test (`Test.csv`): 1,586 records
- **Presence of Required Classes**: Positive, Neutral, and Negative are the only sentiment classes present and all three are well-represented.
- **No Conflict / Mixed Class**: No `conflict` or mixed category exists in the dataset.
- **Language & Script**: Native Bengali written in the Bengali script (Eastern Nagari).
- **Annotation Method**: Human-annotated by 3 native Bengali speakers with majority voting; inter-annotator agreement of Fleiss' Kappa = 0.73.
- **License**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**), permitting academic and research benchmarking.
- **Dataset Integrity**: All original raw CSV files remain untouched and preserved in `sentiment-analysis/data/raw/bengali/`.
- **Source-Specific Mapping**: This mapping is strictly defined for SentNoB's integer encoding (`0=Neutral`, `1=Positive`, `2=Negative`) and must not be assumed for other language sources.

### Known Project Limitation: Social-Media Discourse vs. Pure Customer Reviews
- **Domain Composition**: SentNoB comprises real-world public user comments and social-media discourse collected from YouTube, Facebook, and news outlets across 13 topics (politics, education, entertainment, sports, tech, etc.).
- **Domain Difference Limitation**: Dedicated customer-feedback datasets in Bengali (such as restaurant reviews) only contain binary labels (Positive/Negative) and lack a Neutral class. SentNoB was selected because it fulfills the mandatory 3-class requirement, but downstream evaluation should account for informal social media phrasing, slang, and colloquial dialectal forms rather than structured consumer product reviews. This domain difference is a documented project limitation.

---

## 5. Telugu — TEL-NLP / Telugu_Sentiment

Based on the raw data acquisition and verification of the official Telugu sentiment dataset (`Sentiment_train.csv`, `Sentiment_valid.csv`, `Sentiment_test.csv`), the following mapping rules are defined:

| Raw Source Label (`Sentiment`) | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
| :---: | :---: | :---: | :---: | :---: |
| **`neg`** | 6,746 | **Include** | Negative | **`0`** |
| **`neutral`** | 18,908 | **Include** | Neutral | **`1`** |
| **`pos`** | 9,488 | **Include** | Positive | **`2`** |

### Mapping Details & Characteristics
- **Exact Raw-to-Canonical Mapping**:
  - Raw label **`neg`** $\rightarrow$ **Negative** $\rightarrow$ Canonical ID **`0`**
  - Raw label **`neutral`** $\rightarrow$ **Neutral**  $\rightarrow$ Canonical ID **`1`**
  - Raw label **`pos`** $\rightarrow$ **Positive** $\rightarrow$ Canonical ID **`2`**
- **Dataset Identity**: `Telugu_Sentiment` / `TEL-NLP` benchmark suite.
- **Citation & Research Reference**:
  - *Mounika Marreddy, Subba Reddy Oota, Lakshmi Sireesha Vakada, Venkata Charan Chinni, and Radhika Mamidi. "Am I a Resource-Poor Language? Data Sets, Embeddings, Models and Analysis for four different NLP tasks in Telugu Language." ACM Transactions on Asian and Low-Resource Language Information Processing (TALLIP).*
  - Associated multi-task research: *Marreddy et al., "Multi-Task Text Classification using Graph Convolutional Networks for Large-Scale Low Resource Language", arXiv:2205.01204 (2022).*
- **Total Records**: **35,142 records** across the pre-defined official splits:
  - Training (`Sentiment_train.csv`): 24,599 records (`neutral`: 13,213, `pos`: 6,635, `neg`: 4,751)
  - Validation (`Sentiment_valid.csv`): 3,510 records (`neutral`: 1,876, `pos`: 940, `neg`: 694)
  - Test (`Sentiment_test.csv`): 7,033 records (`neutral`: 3,819, `pos`: 1,913, `neg`: 1,301)
- **Presence of Required Classes**: All three mandatory classes (`neg`, `neutral`, `pos`) are present across all splits.
- **No Additional Classes**: No `conflict`, `mixed`, or unlabelled entries exist.
- **Language & Script**: Primarily native Telugu written in the Telugu script (100.00% of sentences contain Telugu script; 83.51% of characters are Telugu Unicode). Code-mixing with Latin script is minimal (1.34% of sentences containing acronyms or scores).
- **Annotation Method**: Dataset annotation was performed by five native Telugu speakers according to the associated research documentation.
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**).
- **Dataset Integrity**: Raw dataset files remain unaltered in content, preserving original record text, ordering, and labels (with folder and validation filename housekeeping applied to standardize on `sentiment-analysis/data/raw/telugu/`).
- **Source-Specific Mapping**: This raw-to-canonical mapping is specific to the `Telugu_Sentiment` string label schema (`neg`, `neutral`, `pos`) and must not be assumed for other language sources.

### Known Project Limitation: Multi-Domain News / Commentary vs. Pure Customer Feedback
- **Domain Composition**: The dataset consists of multi-domain Telugu news articles and public discourse covering sports, regional/national politics, cinema and entertainment announcements, and general news events.
- **Domain Mismatch Limitation**: Because the overall VOCX AI project targets customer feedback and enterprise product support intelligence, downstream cross-lingual evaluation and transfer learning should account for domain shifts (e.g., journalistic commentary, political debates, and sports coverage vs. customer complaints and feature requests). This domain difference is a documented project limitation.

---

## 6. Tamil — TamilSentiMix / DravidianCodeMix (Accepted — DECISION-002)

Based on the raw data audit of `Tamil_first_ready_for_sentiment.csv` (15,744 rows, TSV format without header) and the source-level annotation framework interpretation confirmed in DECISION-002, the following mapping is accepted:

| Raw Source Label | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
| :--- | :---: | :---: | :---: | :---: |
| **`Positive`** | 10,559 | **Include** | Positive | **`2`** |
| **`Negative`** | 2,037 | **Include** | Negative | **`0`** |
| **`unknown_state`** | 850 | **Include** (= source Neutral) | Neutral | **`1`** |
| **`Mixed_feelings`** | 1,801 | **Exclude** | Aspect-level conflict | — |
| **`not-Tamil`** | 497 | **Exclude** | Non-target language noise | — |

**Effective usable rows after exclusions: 13,446**

### Mapping Details & Rationale
- **Exact Raw-to-Canonical Mapping**:
  - Raw label **`Negative`** $\rightarrow$ **Negative** $\rightarrow$ Canonical ID **`0`**
  - Raw label **`unknown_state`** $\rightarrow$ **Neutral** $\rightarrow$ Canonical ID **`1`**
  - Raw label **`Positive`** $\rightarrow$ **Positive** $\rightarrow$ Canonical ID **`2`**
- **Why `unknown_state` Maps to Neutral**: The corpus originates from the DravidianCodeMix annotation framework. Within that framework the neutral sentiment state is defined as text carrying **no explicit or implicit emotional indicator**. The label `unknown_state` is the source corpus's designated term for this neutral-state category. This is the source-defined semantic interpretation, not a heuristic or invented mapping.
- **Why `Mixed_feelings` Is Excluded**: Sentences labeled `Mixed_feelings` contain aspect-level mixed polarity (some positive aspects alongside negative aspects). Forcing them into a single sentence-level polarity class would introduce noise. These are excluded, consistent with how `conflict` sentences are excluded from Hindi.
- **Why `not-Tamil` Is Excluded**: Records labeled `not-Tamil` are non-Tamil language content (Malay, Hindi, English sentences, etc.) that are out-of-scope for the Tamil sentiment pipeline.
- **Dataset Identity**: TamilSentiMix corpus (`Tamil_first_ready_for_sentiment.csv`), from the DravidianCodeMix shared task framework.
- **Dataset Source & License**: Not verified locally from a bundled README — requires source-level confirmation for specific redistribution terms.
- **Dataset Integrity**: The raw file remains completely untouched in `sentiment-analysis/data/raw/tamil/`.
- **Source-Specific Mapping**: This raw-to-canonical mapping is specific to the DravidianCodeMix label schema and must not be assumed for other language sources.

### Known Project Limitations
- **Romanized / Code-Mixed Script**: The corpus is **99.83% Romanized Tamil (Tanglish)** written in Latin script, with only 0.15% native Tamil Unicode characters. All other Indic pipelines in this project (Hindi, Marathi, Bengali, Telugu) use their respective native scripts. This is a documented structural difference.
- **Domain Mismatch**: Text consists of YouTube movie trailer fan comments and social media discourse rather than customer product feedback or enterprise service text. This is a documented domain limitation for the Tamil slice.
- **Class Imbalance**: After exclusions, Positive (10,559), Negative (2,037), and Neutral/`unknown_state` (850) are severely imbalanced. Preprocessing must address this via stratified sampling, oversampling, or weighted loss.
- **No Official Splits**: A single unpartitioned file is present; stratified train/validation/test splits must be created during preprocessing.


---

## 7. English — Yelp Review Full (Audit & Provisional Mapping)

Based on the raw data audit of the Apache Parquet files (`train-00000-of-00001.parquet` and `test-00000-of-00001.parquet`), the following raw label distribution is documented:

| Raw Integer Label (`label`) | Star Rating Equivalent | Raw Count (Train + Test) | Percentage | Planned Action | Target Canonical Label | Canonical Integer ID |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0`** | 1 Star | 140,000 | 20.00% | **Provisional Collapse** | Negative | **`0`** |
| **`1`** | 2 Stars | 140,000 | 20.00% | **Provisional Collapse** | Negative | **`0`** |
| **`2`** | 3 Stars | 140,000 | 20.00% | **Provisional Collapse** | Neutral | **`1`** |
| **`3`** | 4 Stars | 140,000 | 20.00% | **Provisional Collapse** | Positive | **`2`** |
| **`4`** | 5 Stars | 140,000 | 20.00% | **Provisional Collapse** | Positive | **`2`** |

### Key Audit Findings & Mapping Plan
- **Dataset Identity**: Yelp Review Full benchmark dataset.
- **Total Records**: **700,000 records** (Train: 650,000; Test: 50,000), perfectly balanced (140,000 samples per star class).
- **Format**: Apache Parquet with `'text'` and `'label'` columns.
- **Script & Language**: Native English in Latin orthography.
- **Domain**: Authentic customer reviews across restaurants, service industries, retailers, and local businesses.
- **Domain Alignment**: High (100% direct alignment with VOCX AI customer feedback objective).
- **Annotation & License**: Standard Yelp academic dataset benchmark. (*Specific redistribution terms: Not verified locally — requires source-level confirmation*).
- **Provisional Mapping Policy**: The raw parquet files remain completely untouched. Collapsing 5-star ratings into 3 canonical classes (`1-2 stars -> Negative`, `3 stars -> Neutral`, `4-5 stars -> Positive`) will be executed explicitly during the preprocessing phase.

---

## 8. Dataset Integrity & Language Scope Summary

- **Raw Data Unaltered**: Raw dataset files across all six languages remain in their original formats without in-place modification or destructive cleaning.
- **Per-Language Specifications**: Because annotation conventions vary substantially across resources (XML in IITP Hindi, signed integers in L3Cube Marathi, numeric codes in SentNoB Bengali, string labels in Telugu TEL-NLP, multi-class Romanized Tanglish in Tamil, and 5-star Parquet in English), each language pipeline maintains its own verified specification.
- **Phase Boundary**: All data remains in the raw storage tier. Preprocessing, dataset merging, train/val splitting, and modeling remain blocked until all project schema decisions are finalized.


