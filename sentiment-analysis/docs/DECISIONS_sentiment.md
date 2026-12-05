# Sentiment Analysis Module — Architecture & Dataset Decisions Log

This document records architectural, dataset selection, and schema decisions made for Member 4 (Sentiment Analysis).

---

### DECISION-000: Confirmed Production Architecture and English-only Sentiment

- **Date**: September 2026
- **Status**: **ACCEPTED — FINAL PRODUCTION ARCHITECTURE**
- **Scope**: Member 4 — Sentiment Analysis production interface

#### Final Team Pipeline

User Review
    ↓
Language Detection
    ↓
Translation
    ↓
Category Classification
    ↓
Sentiment Analysis
    ↓
Dashboard

This architecture is final and supersedes the earlier multilingual sentiment-first pipeline.

#### Production Requirement for Member 4

Member 4 receives English translated text from the upstream translation stage. The active production sentiment system is therefore an English-only classifier operating on translated customer feedback. The production interface is:

English translated text
    ↓
Sentiment Model
    ↓
Negative / Neutral / Positive
    ↓
confidence + scores

#### Canonical Labels

The canonical sentiment schema remains:
- **0 = Negative**
- **1 = Neutral**
- **2 = Positive**

#### Verified English Training Dataset

The verified English training dataset is the Yelp Review Full corpus. The production model is trained on the verified English split contract:
- Train: **584,978**
- Validation: **64,998**
- Test: **50,000**

#### Superseded But Retained Multilingual Work

The previous multilingual MuRIL / IndicBERT sentiment work remains in the repository as a historical experiment, not as the active production solution. It must be retained in place and must not be deleted because other repository references and training artifacts still depend on it. This work is now explicitly documented as:
- **superseded for production**
- **retained as an experiment**
- **not the active Member 4 deployment path**

#### Why This Change Was Required

The confirmed team architecture performs translation before sentiment analysis. Therefore, the final production objective is a robust English sentiment classifier, not a multilingual first-pass sentiment model. This reduces design ambiguity and keeps Member 4 aligned to the actual downstream input contract.

---

## Decision Log

### DECISION-001: Rejection of TamilSentiMix as Final Tamil Training Dataset

- **Date**: September 2026
- **Status**: ~~REJECTED~~ **SUPERSEDED by DECISION-002**
- **Affected File**: `sentiment-analysis/data/raw/tamil/Tamil_first_ready_for_sentiment.csv`
- **Context**: 
  The VOCX AI Sentiment Analysis module requires a consistent 3-class classification schema (`0 = Negative`, `1 = Neutral`, `2 = Positive`) across all six target languages (Hindi, Marathi, Bengali, Telugu, Tamil, and English) to power multilingual customer feedback intelligence.

- **Original Decision**:
  Reject the current TamilSentiMix dataset as the final Tamil training dataset.

- **Original Reasons (Recorded for History)**:
  1. The dataset had no explicit `Neutral` label — it contained `Positive`, `Negative`, `Mixed_feelings`, `unknown_state`, and `not-Tamil`.
  2. Mapping `unknown_state` to Neutral was initially judged a synthetic/heuristic invention.
  3. The dataset is 99.83% Romanized Tanglish (Latin script), not native Tamil script.
  4. Text consists of YouTube movie trailer comments, not customer feedback.

> **Why DECISION-001 is superseded**: Source-level annotation research confirmed that `unknown_state` is **not** a synthetic or heuristic mapping. Under the DravidianCodeMix annotation framework from which this corpus originates, `unknown_state` is the framework's defined label for text carrying no explicit or implicit emotional indicator — the semantic equivalent of the neutral sentiment state. The original rejection was based on an incomplete reading of the annotation scheme. The Romanized-script and domain-mismatch concerns are retained as **documented limitations**, not rejection criteria. See DECISION-002.

---

### DECISION-002: Accept TamilSentiMix with Source-Semantic Neutral Mapping

- **Date**: September 2026
- **Status**: **ACCEPTED with documented limitations**
- **Supersedes**: DECISION-001
- **Affected File**: `sentiment-analysis/data/raw/tamil/Tamil_first_ready_for_sentiment.csv`

- **Decision**:
  **Accept `Tamil_first_ready_for_sentiment.csv` as the Tamil training dataset** using the source-semantic mapping defined below.

- **Rationale — Why `unknown_state` Is the Source Neutral Category**:
  The corpus originates from the DravidianCodeMix annotation framework. Within that framework, the sentiment annotation scheme defines the neutral sentiment state as text that carries **no explicit or implicit emotional indicator** — neither positive nor negative affect. The label `unknown_state` is the source corpus's term for this neutral-state category. This is **not** a heuristic re-labeling or synthetic invention; it is the source-defined semantic equivalent of Neutral for this dataset. The term `unknown_state` reflects the annotators' terminology, not an ambiguous or unresolvable category.

- **Approved Canonical Mapping**:

  | Raw Source Label | Raw Count | Action | Target Canonical Label | Canonical Integer ID |
  | :---: | :---: | :---: | :---: | :---: |
  | `Positive` | 10,559 | **Include** | Positive | **`2`** |
  | `Negative` | 2,037 | **Include** | Negative | **`0`** |
  | `unknown_state` | 850 | **Include** (= source Neutral) | Neutral | **`1`** |
  | `Mixed_feelings` | 1,801 | **Exclude** | Aspect-level conflict | — |
  | `not-Tamil` | 497 | **Exclude** | Non-target language noise | — |

- **Effective usable rows after exclusions**: 13,446 (10,559 + 2,037 + 850)

- **Known Limitations (Documented)**:
  1. **Romanized / Code-Mixed Script**: The corpus is **99.83% Romanized Tamil (Tanglish)** written in Latin script with only 0.15% native Tamil Unicode characters. This differs from the native Indic script used by all other language pipelines.
  2. **Domain Mismatch**: Text consists of YouTube movie trailer and social-media fan comments rather than customer product feedback or enterprise service discourse. This is a documented project limitation for the Tamil slice of the multilingual model.
  3. **Class Imbalance**: After exclusions the class distribution is highly skewed — Positive (10,559), Negative (2,037), Neutral (850). This must be addressed via oversampling, weighted loss, or class-balanced sampling during preprocessing.
  4. **No Official Splits**: The dataset is a single unpartitioned file; train/validation/test splits must be created during preprocessing using stratified sampling.
  5. **Source & License**: Not verified from a bundled local README — requires source-level confirmation for specific redistribution terms.

- **Raw File Integrity**: `Tamil_first_ready_for_sentiment.csv` remains completely untouched in `sentiment-analysis/data/raw/tamil/`.

---

### DECISION-003: Multilingual Language Sampling Strategy

- **Date**: September 2026
- **Status**: **ACCEPTED — Primary configuration locked; ablation variant retained**
- **Scope**: Training-time data loading only
- **Affected components**: Future training sampler (not yet implemented)

---

#### Decision

Use smoothed language-level sampling during **training only**, governed by the formula:

$$
P(\text{language}_i) = \frac{n_{\text{train}}(\text{language}_i)^{\alpha}}{\sum_{j} n_{\text{train}}(\text{language}_j)^{\alpha}}
$$

**Primary configuration: α = 0.5**

**Planned ablation: α = 0.3**

---

#### Verified Training Split Counts

These are the exact final counts from the completed individual language preprocessing pilots. They are the inputs to the sampling formula and must not be changed without re-running the corresponding pipeline.

| Language | Code | Training records |
| :--- | :---: | ---: |
| English | `en` | 584,978 |
| Hindi | `hi` | 4,176 |
| Marathi | `mr` | 47,647 |
| Bengali | `bn` | 10,415 |
| Telugu | `te` | 24,457 |
| Tamil | `ta` | 10,640 |
| **Total training** | | **682,310** |

---

#### Rationale

1. **English dominance without correction**: The combined clean dataset contains 827,231 records across six languages. English alone accounts for 699,976 records — 85.73% of the full dataset and 85.73% of the training split. Under fully proportional sampling (α = 1.0), Hindi receives only 0.61% of training exposure per epoch. This makes the training process effectively English-dominated.

2. **Uniform sampling is too aggressive**: Setting α = 0.0 gives each of the six languages an identical 16.67% probability regardless of how much data it has. This would cause the model to see the same small Hindi pool (4,176 training records) as often as the English pool (584,978 records), repeatedly oversampling minority language data to an extreme degree.

3. **α = 0.5 is the chosen primary configuration**: Square-root smoothing (α = 0.5) was identified by both our simulation and the senior methodological review as the standard baseline for temperature-based multilingual language sampling. It produces the following training-time distribution:

| α | English | Hindi | Marathi | Bengali | Telugu | Tamil |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.3 | 37.27% | 8.46% | 17.56% | 11.13% | 14.38% | 11.20% |
| **0.5** | **54.27%** | **4.59%** | **15.49%** | **7.24%** | **11.10%** | **7.32%** |
| 0.7 | 69.79% | 2.19% | 12.06% | 4.16% | 7.56% | 4.22% |
| 1.0 | 85.73% | 0.61% | 6.98% | 1.53% | 3.58% | 1.56% |

   Under α = 0.5:
   - English drops from 85.73% → **54.27%** (a reduction of 31.47 percentage points).
   - Hindi rises from 0.61% → **4.59%**.
   - The English:Hindi sampling ratio falls from 140.08× → **11.84×**.
   - All five Indic languages collectively receive **45.73%** of training samples.

4. **α = 0.3 retained as an ablation**: α = 0.3 pushes English to 37.27% and increases Hindi to 8.46% (EN:HI ratio = 4.40×). This is a more aggressive minority-language boost that may improve per-language Macro-F1 for low-resource languages. It is retained as a planned comparison experiment, not the primary setting.

5. **α = 0.5 is not claimed to be universally optimal**: This is the chosen primary configuration for this experiment. Its relative merit compared to α = 0.3 must be determined empirically through training and evaluation. The exponent must remain configurable.

---

#### Explicit Constraints (Must be respected in implementation)

1. **Training only**: This sampling strategy applies exclusively to the training data-loading mechanism. It does not alter, filter, or delete any records from the master dataset.
2. **Validation and test are untouched**: Validation and test splits are evaluated on their natural unsampled distribution. No language weighting is applied during evaluation.
3. **Master dataset preserved**: The full 827,231-record cleaned dataset remains the canonical master. Sampling is a training-time mechanism, not a data-modification step.
4. **Reproducibility**: The random seed used for sampling must be configurable and explicitly logged in every training run. Default seed = 42.
5. **Configurability**: α must be a configurable hyperparameter. It must never be hardcoded without clear documentation of its value.
6. **Orthogonal to class weighting**: Per-language sentiment class imbalance (e.g., Tamil's 12.36× positive/neutral ratio) is addressed separately via per-language class-weighted loss functions, which are a distinct and subsequent implementation step.

---

#### Reference Evidence

This decision was informed by:
- The completed multilingual distribution audit (`scripts/audit_multilingual_distribution.py`) establishing 827,231 total records and the English dominance figures.
- The language-sampling simulation (`scripts/simulate_language_sampling.py`) computing exact probability tables for α ∈ {0.0, 0.3, 0.5, 0.7, 1.0}.
- The global exact-text leakage audit (`scripts/audit_global_text_leakage.py`) confirming zero cross-split leakage globally and zero cross-language conflicting-label collisions.
- Senior methodological review identifying α = 0.5 as the standard square-root smoothing baseline in multilingual NLP literature.

---

#### What Has NOT Been Implemented Yet

- The language sampler has been built and verified in `scripts/language_sampler.py`.
- No class-weighted loss has been implemented.
- No model has been trained.
- No dataset files have been written to disk.
- The preprocessing scripts for all six languages remain unmodified.

---

### DECISION-004: Per-Language Sentiment Class Weighting

- **Date**: September 2026
- **Status**: **ACCEPTED — Primary configuration locked; raw-weight ablation retained**
- **Scope**: Training-time loss calculation only
- **Affected components**: Future loss computation / criterion (not yet implemented)

---

#### Decision

Use **normalized square-root-smoothed inverse-frequency class weighting**, calculated independently for each language using **ONLY that language's TRAINING split**.

---

#### Primary Weight Calculation Method

For each language $L$ independently, using only its training records:

1. **Step 1: Compute raw normalized inverse-frequency weights**
   $$w_c^{\text{raw}} = \frac{N}{K \cdot n_c}$$
   where:
   - $N$ = total number of training records for language $L$
   - $K = 3$ sentiment classes (0 = Negative, 1 = Neutral, 2 = Positive)
   - $n_c$ = number of training records in class $c$ for language $L$

2. **Step 2: Apply square-root smoothing**
   $$w_c^{\text{sqrt}} = \sqrt{w_c^{\text{raw}}}$$

3. **Step 3: Renormalize weights**
   Renormalize the three resulting weights so that their frequency-weighted mean within that language equals 1:
   $$\mu = \sum_{c=0}^{K-1} \left(\frac{n_c}{N}\right) w_c^{\text{sqrt}}$$
   $$w_c^{\text{final}} = \frac{w_c^{\text{sqrt}}}{\mu}$$

The final weights redistribute loss emphasis among classes without altering the average loss scale for that language.

---

#### Verified Training Class Distributions

Derived strictly from the verified training splits of the six completed preprocessing pipelines:

| Language | Code | Training Records | Negative (0) | Neutral (1) | Positive (2) |
| :--- | :---: | ---: | ---: | ---: | ---: |
| English | `en` | 584,978 | 40.00% | 20.00% | 40.00% |
| Hindi | `hi` | 4,176 | 13.60% | 42.60% | 43.80% |
| Marathi | `mr` | 47,647 | 33.46% | 33.46% | 33.08% |
| Bengali | `bn` | 10,415 | 34.24% | 23.99% | 41.77% |
| Telugu | `te` | 24,457 | 19.33% | 53.72% | 26.95% |
| Tamil | `ta` | 10,640 | 15.23% | 6.34% | 78.42% |

---

#### Resulting Normalized Sqrt-Smoothed Weights (Primary Configuration)

Approximate resulting normalized sqrt-smoothed weights per language:

| Language | Code | Negative (0) | Neutral (1) | Positive (2) | Frequency-Weighted Mean |
| :--- | :---: | ---: | ---: | ---: | ---: |
| English | `en` | 0.923 | 1.306 | 0.923 | 1.000 |
| Hindi | `hi` | 1.611 | 0.910 | 0.898 | 1.000 |
| Marathi | `mr` | 0.998 | 0.998 | 1.003 | 1.000 |
| Bengali | `bn` | 0.993 | 1.186 | 0.899 | 1.000 |
| Telugu | `te` | 1.344 | 0.806 | 1.139 | 1.000 |
| Tamil | `ta` | 1.677 | **2.600** | 0.739 | 1.000 |

---

#### Rationale & Risk Mitigation

1. **Identified Risk of Raw Inverse-Frequency**:
   In Tamil training data, Neutral is only 6.34% of records ($n_{\text{neutral}} = 675$). Standard inverse-frequency weighting yields a weight of **$\approx 5.26\times$**. When paired with the $\alpha = 0.5$ language sampler (which increases Tamil exposure beyond its raw dataset share), this $5.26\times$ weight was identified as excessively aggressive, creating a substantial risk of gradient instability and distortion.
2. **Square-Root Smoothing vs. Hard Threshold**:
   Square-root smoothing moderates the Tamil Neutral weight from **5.26× down to 2.60×** in a continuous, mathematically principled manner without introducing an arbitrary hard threshold (such as an ad-hoc clamp at 3.0).
3. **Strict Decoupling of Language and Class Imbalance**:
   Language-level imbalance and class-level imbalance are addressed through two independent mechanisms:
   - **Language Sampler ($\alpha = 0.5$)**: Determines *how often* each language is drawn during training.
   - **Per-Language Class Weights**: Determines *how strongly* each class contributes to the loss within that language when drawn.
   Because class weights are frequency-normalized within each language ($\sum_c p_c w_c = 1$), they do not alter the overall loss magnitude or training frequency of that language.
4. **Per-Language Calculation**:
   Majority classes diverge sharply across languages (Tamil is 78.42% Positive; Telugu is 53.72% Neutral; English is 40/20/40 balanced). Global class weights would severely misallocate loss penalties across languages.
5. **No Claim of Universal Optimality**:
   This choice does not prove the method is universally optimal; it is the locked primary experimental configuration to be evaluated empirically against planned ablations.

---

#### Important Design Rules

1. **Weights are calculated independently per language**: Each language has its own distinct 3-class weight vector.
2. **Only TRAINING data is used**: Weights are computed strictly from the training split of each language.
3. **Validation and test are never used**: Validation and test splits are never used to compute weights.
4. **Validation/test distributions remain untouched**: Evaluation loss and evaluation metrics remain completely unweighted.
5. **Language sampling remains independent**: Language sampling is already locked at $\alpha = 0.5$. Do not combine language sampling and class weighting into a single compound weighting formula.
6. **Configurable**: The class-weight formula must remain configurable in code for experimental ablations.

---

#### Planned Ablations & Alternatives

- **Ablation 1 (Raw Inverse-Frequency)**: Normalized inverse-frequency weights without square-root smoothing ($w_c^{\text{raw}}$).
- **Focal Loss**: Not part of the primary configuration. Focal loss remains a future optional ablation if class weighting alone proves insufficient.

---

#### What Has NOT Been Implemented Yet

- No training loss function or PyTorch loss criterion has been implemented.
- No model has been trained.
- No training code has been modified.
- No processed dataset files have been written to disk.
- Preprocessing scripts for all six languages remain completely unmodified.

