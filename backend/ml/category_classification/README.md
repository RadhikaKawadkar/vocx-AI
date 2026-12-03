# VOCX AI — Category Classification Module

## 1. Problem Statement
In the **VOCX AI — Multilingual Customer Feedback Intelligence Platform**, customer feedback arrives across multiple channels (PlayStore, AppStore, Support Tickets, Twitter, Surveys, CSV/JSON imports) and multiple Indian regional languages. Following language detection and English normalization/translation, downstream analytics, sentiment tracking, and automation routing require accurate classification of every feedback item into a concise, actionable operational category.

This module solves the multi-class text classification problem of mapping each customer review into **five primary operational categories**:
1. **Payment**
2. **Delivery**
3. **Refund**
4. **Technical**
5. **Login**

---

## 2. Objective
- Build a reproducible, leak-free dataset preparation and exploratory analysis pipeline anchored on the Bitext retail/e-commerce dataset and verified supplementary customer support data.
- Develop, tune, and compare a classical NLP baseline (**TF-IDF + Logistic Regression**) against a transformer architecture (**fine-tuned `distilbert-base-uncased`**).
- Select the production model strictly on empirical evaluation (held-out test performance, unseen real-world review generalization, and CPU latency).
- Persist all model artifacts cleanly and integrate inference into the existing VOCX AI FastAPI backend (`POST /api/v1/category/classify`, `POST /api/v1/category/bulk-classify`, `GET /api/v1/category/analytics`) and ingestion pipeline without disrupting other team members' modules.

---

## 3. Dataset Description

### Primary Dataset
- **`bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset`** (`44,884` original rows, `5` columns: `instruction`, `intent`, `category`, `tags`, `response`, `0` missing values).
- **Mapping to 5 Target Categories** (`21,461` rows before mislabel filtering; `23,423` irrelevant intent rows excluded):
  - **Payment**: `pay`, `payment_issue`, `payment_methods`
  - **Delivery**: `damaged_delivery`, `delivery_issue`, `delivery_time`, `missing_item`, `shipping_costs`, `track_delivery`, `wrong_item`
  - **Refund**: `refund_policy`, `refund_status`, `request_refund`, `return_policy`, `return_product`, `return_product_in_store`, `return_product_online`
  - **Technical**: `technical_issue`, `use_app`
  - **Login**: `recover_password`, `open_account`, `change_account`
- **Mislabelled Sample Removal**: Inspection identified `261` rows under `RETURNS/return_product_in_store` that were actually general store product inquiries with no mention of returns, refunds, or sending items back (e.g., *"I'm looking for information about an item in store, how could I find it?"*). These were filtered out, leaving `21,200` usable Bitext rows prior to deduplication.

### Justified Supplementary Datasets
Preliminary inspection of Bitext Retail/E-commerce revealed critical vocabulary gaps for real-world customer feedback: `0` occurrences of `"crash"`, `"freeze"`, `"login"`, `"log in"`, `"sign in"`, `"otp"`, or `"double"`, and only `8` occurrences of `"arrived"`. A preliminary TF-IDF model trained solely on Bitext misclassified *"I was charged twice for my order."* as `Delivery` and *"The application keeps crashing whenever I open it."* as `Login`.

To address these real-world domain gaps without synthetic duplication, two public human-authored/support datasets were incorporated selectively:
1. **`mteb/banking77`** (`10,003` original rows → `2,154` mapped rows): Selected 15 directly aligned short consumer intents (`transaction_charged_twice`, `declined_card_payment`, `card_payment_fee_charged`, `failed_transfer`, `top_up_failed`, `extra_charge_on_statement`, `card_not_working` → `Payment`; `request_refund`, `Refund_not_showing_up`, `reverted_card_payment?` → `Refund`; `card_arrival`, `card_delivery_estimate` → `Delivery`; `passcode_forgotten`, `pin_blocked`, `unable_to_verify_identity` → `Login`).
2. **`Tobi-Bueck/customer-support-tickets`** (`20,000` original rows, `11,922` English rows → `534` mapped rows): Filtered strictly to English tickets with body length `15–260` characters (preventing document-length bias) tagged `Login` (`Login`) or `Crash` / tech-keyword `Bug` (`Technical`).

### Final Cleaned Dataset Statistics (`data/processed/dataset_summary.json`)
- **Total mapped before cleaning**: `23,888`
- **Cleaning operations**:
  - Empty or `< 2` token texts removed: `1`
  - Exact raw duplicates removed: `0`
  - Conflicting-label texts removed: `0`
  - Normalized duplicates removed: `246`
- **Final cleaned dataset size**: `23,641` (`Bitext`: `20,962`, `Banking77`: `2,145`, `Tobi Support Tickets`: `534`)
- **Stratified 80 / 10 / 10 Split** (`seed = 42`, verified `0` overlap across all splits):
  - **Train**: `18,912`
  - **Validation**: `2,364`
  - **Test**: `2,365`

| Category | Total | Share | Train | Validation | Test |
|---|---:|---:|---:|---:|---:|
| Refund | 7,082 | 29.96% | 5,666 | 708 | 708 |
| Delivery | 6,832 | 28.90% | 5,465 | 684 | 683 |
| Payment | 4,019 | 17.00% | 3,215 | 402 | 402 |
| Login | 3,317 | 14.03% | 2,653 | 332 | 332 |
| Technical | 2,391 | 10.11% | 1,913 | 238 | 240 |
| **Total** | **23,641** | **100.00%** | **18,912** | **2,364** | **2,365** |

### Dataset Sources, Attribution & Licensing
This module combines data from three public sources carrying distinct licensing conditions. Raw datasets (`data/raw/`) and derived processed CSV splits (`data/processed/*.csv`) are excluded from Git tracking via `.gitignore` and can be regenerated locally with `prepare_dataset.py`.

| Source Dataset | Original Link | License | Key Terms & Attribution |
|---|---|---|---|
| **Bitext Retail/E-commerce LLM Chatbot Training Dataset** | https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset | **CDLA-Sharing 1.0** | Requires explicit attribution to **Bitext**; any redistributed or modified dataset derivatives must be shared under **CDLA-Sharing 1.0** (Share-Alike). |
| **Banking77** (`mteb/banking77`, originally PolyAI / Casanueva et al., 2020) | https://huggingface.co/datasets/mteb/banking77 | **MIT License** | Permissive; requires retaining the original copyright notice and MIT license attribution. |
| **Customer Support Tickets** (`Tobi-Bueck/customer-support-tickets`) | https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets | **CC-BY-NC-4.0** | Requires attribution to the author (**Tobi-Bueck**) and restricts use and redistribution strictly to **Non-Commercial** purposes. |

> **Attribution Notice**: This work uses the Retail/E-commerce LLM Chatbot Training Dataset created by Bitext (CDLA-Sharing 1.0), selected consumer intents from `mteb/banking77` (MIT), and filtered English support tickets from `Tobi-Bueck/customer-support-tickets` (CC-BY-NC-4.0). Because the combined data spans permissive (`MIT`), Share-Alike (`CDLA-Sharing 1.0`), and Non-Commercial (`CC-BY-NC-4.0`) terms, downstream users must verify compatibility with their intended academic, evaluation, or commercial use.

### Model Redistribution & Mixed-License Review
- **Training Provenance**: Inspection of [`src/prepare_dataset.py`](src/prepare_dataset.py), [`src/train_baseline.py`](src/train_baseline.py), and [`src/train_distilbert.py`](src/train_distilbert.py) confirms that `train.csv` (`18,912` rows) combines samples from all three datasets (`Bitext`: `20,962`, `Banking77`: `2,145`, `Tobi Support Tickets`: `534` across the full `23,641`-row dataset). Both the selected production pipeline (`artifacts/final/tfidf_logreg_pipeline.joblib`) and the candidate DistilBERT model (`artifacts/distilbert/`) were trained on this mixed-source `train.csv`.
- **Temporary Git Exclusion Pending Review**: The trained model binaries (`artifacts/final/tfidf_logreg_pipeline.joblib`, `artifacts/baseline/tfidf_logreg_pipeline.joblib`, and `artifacts/distilbert/model.safetensors`) are **intentionally excluded from Git tracking** via `.gitignore` pending licensing review. Because these models were trained on mixed-license data (`CDLA-Sharing 1.0`, `MIT`, and `CC-BY-NC-4.0`), their redistribution status is currently unresolved and requires review before public or commercial redistribution.
- **Fresh-Clone Requirement**: While all trained model files remain available locally in the original development environment, **a fresh clone of this repository will not contain the `.joblib` or `.safetensors` model binaries**. Before running production category inference (`POST /api/v1/category/classify`, `POST /api/v1/category/bulk-classify`, or automated tests requiring the saved model), you must either generate the model artifacts locally by running the dataset preparation, training, and evaluation commands documented in Section 13 below, or supply the trained artifact through an approved distribution method (e.g., setting `CATEGORY_MODEL_DIR`).

---

## 4. Data Preprocessing
Implemented in [`src/preprocessing.py`](src/preprocessing.py) and shared identically across training, evaluation, and FastAPI inference:
- **Validation**: [`validate_review_text`](src/preprocessing.py) rejects non-strings, empty/whitespace strings, and inputs lacking alphanumeric characters.
- **Noise Removal**: Strips HTML tags, URLs (`http/https/www`), email addresses, and Bitext slot placeholders (`{{...}}`).
- **Negation Preservation**: Expands contractions (`can't` → `cannot`, `haven't` → `have not`, `didn't` → `did not`, etc.) and retains negation words (`not`, `never`, `unable`, `no`) rather than aggressively applying stopword removal.
- **Punctuation & Whitespace Normalization**: Collapses repeated punctuation (`!!!` → `!`), strips erratic symbols while keeping sentence punctuation, lowercases, and normalizes whitespace.

---

## 5. Exploratory Data Analysis
Generated by [`src/run_eda.py`](src/run_eda.py) and saved under `eda/outputs/`:
- `category_distribution.png` — Class distribution and percentage breakdown.
- `text_length_distribution.png` — Word count density histogram and spread per category.
- `top_words_by_category.png` — Top 12 informative tokens per category.
- `source_composition_by_category.png` — Source dataset mix across categories.

**Key EDA Findings (`eda/outputs/eda_summary.json`)**:
- **Class Imbalance**: Max-to-min ratio is `2.96:1` (`Refund` `7,082` vs. `Technical` `2,391`), handled via class weighting rather than synthetic oversampling.
- **Text Length**: Overall mean length is `12.07` words (95th percentile `17.0` words, max `79` words); `Technical` has the longest reviews (mean `15.02`, p95 `32.0` words) due to support-ticket crash descriptions.
- **Lexical Signal**: Top tokens cleanly separate classes (`payment`/`card`/`transfer`, `delivery`/`package`/`shipment`, `return`/`refund`/`reimbursement`, `app`/`work`/`mobile`/`error`, `account`/`password`/`reset`/`hacked`).

---

## 6. Model Architectures Considered
1. **Baseline — TF-IDF + Logistic Regression** ([`src/train_baseline.py`](src/train_baseline.py)):
   - Evaluates 4 feature/regularization configurations (word unigrams, word bigrams `C=1.0` & `C=3.0`, and Word `(1,2)` + Char-wb `(3,5)` FeatureUnion `C=2.0`) with `class_weight="balanced"`.
   - Word + character-ngram FeatureUnion captures both semantic phrases and typo resilience (e.g., `packge`, `delivred`, `appliaction`, `passwrd`).
2. **Transformer — Fine-Tuned DistilBERT** ([`src/train_distilbert.py`](src/train_distilbert.py)):
   - Starts from pretrained `distilbert-base-uncased` weights (**fine-tuned, not trained from scratch**) with a 5-class sequence classification head.
   - Uses length-bucketed dynamic batching (`max_length=64`), smoothed inverse-frequency `CrossEntropyLoss` weights computed strictly on the training split, AdamW (`lr=4e-5`), linear warmup (`10%`) + decay, gradient clipping (`max_norm=1.0`), and checkpointing on best validation Macro F1.

---

## 7. Training Methodology & Hyperparameters

### Baseline Hyperparameter Search (Validation Split, `n = 2,364`)
| Variant | Features | C | Class Weight | Train Time | Val Accuracy | Val Macro F1 |
|---|---|---:|---|---:|---:|---:|
| `word_unigram_C1_balanced` | Word `(1,1)`, 20k | 1.0 | balanced | 1.22s | 0.9911 | 0.9921 |
| `word_bigram_C1_balanced` | Word `(1,2)`, 30k | 1.0 | balanced | 2.22s | 0.9903 | 0.9903 |
| `word_bigram_C3_balanced` | Word `(1,2)`, 30k | 3.0 | balanced | 2.68s | 0.9937 | 0.9934 |
| **`word_char_union_C2_balanced`** | **Word `(1,2)` 30k + Char-wb `(3,5)` 25k** | **2.0** | **balanced** | **6.58s** | **0.9966** | **0.9966** |

### DistilBERT Fine-Tuning (`distilbert-base-uncased`, CPU 10 threads, `seed = 42`)
- **Hyperparameters**: `epochs=2`, `batch_size=32`, `learning_rate=4e-5`, `weight_decay=0.01`, `max_length=64`, `early_stopping_patience=2`.
- **Smoothed Class Weights**: `Payment=1.0847`, `Delivery=0.8319`, `Refund=0.8170`, `Technical=1.4061`, `Login=1.1940`.
- **Training Progression** (`3,095.04s` total):
  - **Epoch 1**: `train_loss=0.2180`, `val_loss=0.0124`, `val_accuracy=0.9975`, `val_macro_f1=0.9975` (`1570.5s`)
  - **Epoch 2**: `train_loss=0.0078`, `val_loss=0.0073`, `val_accuracy=0.9987`, `val_macro_f1=0.9987` (`1523.8s`)

---

## 8. Evaluation Metrics & Error Analysis
Evaluated on the held-out test set (`n = 2,365`) and an independent 20-sample unseen real-world review suite (`artifacts/model_comparison.json`).

### Per-Category Test Performance
**TF-IDF (Word+Char) + Logistic Regression (`test_accuracy = 0.9949`, `macro_f1 = 0.9947`)**:
| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Payment | 0.9876 | 0.9900 | 0.9888 | 402 |
| Delivery | 0.9956 | 0.9971 | 0.9963 | 683 |
| Refund | 0.9972 | 0.9944 | 0.9958 | 708 |
| Technical | 0.9917 | 1.0000 | 0.9959 | 240 |
| Login | 1.0000 | 0.9940 | 0.9970 | 332 |

**Fine-Tuned DistilBERT (`test_accuracy = 0.9966`, `macro_f1 = 0.9962`)**:
| Category | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| Payment | 0.9950 | 0.9851 | 0.9900 | 402 |
| Delivery | 1.0000 | 1.0000 | 1.0000 | 683 |
| Refund | 0.9958 | 0.9972 | 0.9965 | 708 |
| Technical | 0.9917 | 1.0000 | 0.9959 | 240 |
| Login | 0.9970 | 1.0000 | 0.9985 | 332 |

### Confusion Pair Analysis (Test Set)
- **Payment vs. Refund**: `5` confusions in TF-IDF (`2` Payment→Refund, `3` Refund→Payment); `5` confusions in DistilBERT (`3` Payment→Refund, `2` Refund→Payment).
- **Technical vs. Login**: `2` confusions in TF-IDF (`2` Login→Technical); `0` in DistilBERT.
- **Delivery vs. Refund**: `1` confusion in TF-IDF (`1` Refund→Delivery); `0` in DistilBERT.

### Confidence Scores & Calibration Audit
Evaluated on `test.csv` (`n = 2,365`) for the selected TF-IDF + Logistic Regression pipeline:
- **Mean max confidence**: `0.9806` | **Test accuracy**: `0.9949`
- **Multiclass Brier score**: `0.00775` | **10-bin Expected Calibration Error (ECE)**: `0.01529`
- **Important Caveat**: `predict_proba()` returns **raw multinomial Logistic Regression probability estimates** trained with `class_weight="balanced"` (which adjusts effective class priors). No post-hoc probability calibration (such as Platt scaling or isotonic regression) was applied; confidence scores should be interpreted as uncalibrated model scores, particularly on out-of-distribution inputs.

### Dataset Splitting & Template Leakage Audit
- **Exact normalized `clean_text` overlap**: `0` across `train`/`val`/`test`.
- **Template-level overlap finding**: Because the Bitext dataset (`20,962` of `23,641` rows) consists of template-paraphrased utterances, stripping polite frames/fillers shows that **`539 / 2,365` (`22.8%`)** of `test.csv` rows share a stripped template skeleton with `train.csv`, **`76 / 2,365` (`3.2%`)** have bigram TF-IDF cosine similarity `>= 0.95`, and **`668 / 2,365` (`28.2%`)** have cosine similarity `>= 0.85` (median `0.7753`).
- Therefore, high held-out `test.csv` scores (`99.49%` / `99.66%`) reflect **in-distribution template performance**, whereas real-world generalization must be assessed separately on out-of-template customer reviews.

---

## 9. Model Comparison & Final Model Selection
| Model | Held-Out Test Acc (`n=2,365`) | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Preliminary Unseen Acc (`n=20`) | CPU Latency / Review |
|---|---:|---:|---:|---:|---:|---:|---:|
| **TF-IDF (Word+Char) + LogReg** | **0.9949** | **0.9944** | **0.9951** | **0.9947** | **0.9949** | **0.9500 (19/20)** | **0.178 ms** |
| Fine-Tuned DistilBERT | 0.9966 | 0.9959 | 0.9964 | 0.9962 | 0.9966 | 0.8000 (16/20) | 26.991 ms |

### Final Selection: **TF-IDF (Word + Char N-grams) + Logistic Regression**
**Evidence-Based Justification**:
1. **Superior Preliminary Real-World Generalization (`95%` vs `80%`)**: Although the 20-review unseen suite is a small preliminary evaluation rather than a large-scale real-world benchmark, it clearly distinguished out-of-template behavior from in-distribution `test.csv` accuracy. DistilBERT overfit sharp Bitext template triggers (predicting `"The application keeps crashing whenever I open it."` as `Login` at `0.9625` raw softmax score due to `open_account`, and `"Screen freezes on the checkout page..."` as `Payment` at `0.9979`). TF-IDF + Logistic Regression correctly classified `19/20` unseen reviews (including all 5 core examples and all 5 spelling-mistake reviews), missing only `"OTP is not coming and I am locked out when trying to sign in."` (`Payment` `0.5225`, since `"otp"` does not appear in Bitext/Banking77/Tobi).
2. **Equivalent Held-Out Test Performance (`99.49%` vs `99.66%`)** with `0.00775` Brier score and `0.01529` ECE.
3. **~150x Faster CPU Inference (`0.178 ms` vs `26.991 ms`)** and minimal memory footprint (`1.69 MB` saved pipeline) for FastAPI production deployment.

Saved final artifacts live in `backend/ml/category_classification/artifacts/final/` (both candidate models remain preserved in `artifacts/baseline/` and `artifacts/distilbert/`).

---

## 10. API Integration
- **Inference Service**: [`backend/app/services/category_service.py`](../../app/services/category_service.py) lazily loads [`CategoryClassifier`](src/predictor.py) once from `CATEGORY_MODEL_DIR` (defaulting to `artifacts/final/`), never retraining on requests.
- **Pipeline Contract**: [`resolve_text_for_category`](../../app/services/category_service.py) ensures downstream classification receives translated English text from the upstream Language Detection → Translation stage (used by `ingestion_service.py`, `sample_seeder.py`, and `bulk_classify_database`).
- **FastAPI Endpoints** ([`backend/app/api/v1/category.py`](../../app/api/v1/category.py)):
  - `POST /api/v1/category/classify` — validates input (`min_length=1`, `max_length=5000`, non-empty alphanumeric check), returns HTTP `422` on invalid/empty input, and returns:
    ```json
    {
      "category": "Delivery",
      "primary_category": "Delivery",
      "confidence": 0.9848,
      "secondary_categories": []
    }
    ```
    *(Includes both `category` and `primary_category` + `secondary_categories` for full compatibility with the existing React UI and REST consumers.)*
  - `POST /api/v1/category/bulk-classify` — classifies stored DB feedback records.
  - `GET /api/v1/category/analytics` — returns category distribution, negative counts, and real mean confidence.

---

## 11. Testing Results
- **Unit & Behavioral Tests** (`backend/tests/test_category_classifier.py`): **26 / 26 passed** (covering all 5 categories, short/long reviews, typos, punctuation/URLs/HTML, ambiguous input, empty/invalid types, and negation preservation).
- **FastAPI Integration Tests** (`backend/tests/test_category_api.py`): **11 / 11 passed** against an isolated temporary SQLite database (covering `/api/v1/category/classify`, validation errors `422`, ingestion → translation → category → analytics pipeline, bulk classify, and regression checks on `/health`, `/language/detect`, `/translation/translate`, `/sentiment/predict`, `/nlp/analyze`, and `/analytics/dashboard`).

---

## 12. Limitations & Future Improvements
- **Limitations**:
  - **Template-level overlap in training/test splits**: Random stratified splitting on Bitext leaves `22.8%` stripped template-skeleton overlap between train and test; in-distribution `test.csv` accuracy overstates generalization to completely novel phrasing.
  - **Small unseen evaluation suite**: The 20-review unseen test set is a small preliminary evaluation; broader real-world multi-domain customer feedback testing is still needed.
  - **Uncalibrated raw probability scores**: Returned `confidence` values are raw Logistic Regression `predict_proba()` estimates (with `class_weight="balanced"`) without post-hoc calibration.
  - **Domain vocabulary gaps**: Region-specific payment/auth terms absent from public English datasets (e.g., `"OTP"`, `"UPI"` edge combinations like `"OTP is not coming"`) remain prone to misclassification.
  - **Upstream translation & sentiment integration limitations**:
    - Category Classification relies on upstream translation quality when non-English feedback lacks an exact match in `translation_service.py`.
    - As an upstream integration limitation (outside the Category module), `SentimentService` / `nlp_engine.analyze_sentiment` currently evaluates `original_text` rather than `english_translation`, so non-English inputs without native-script lexicon coverage (e.g., Hindi Devanagari) may receive `Neutral (0.0)` sentiment even when Category Classification receives translated English text via `resolve_text_for_category`.
  - **Single-label output**: Assigns one primary category even when a review mentions multiple issues (though `secondary_categories` exposes runner-up scores).
- **Future Improvements**:
  - Split future Bitext evaluations by template-cluster group (`GroupShuffleSplit`) to eliminate template-skeleton correlation between train and test.
  - Apply post-hoc probability calibration (Platt scaling or isotonic regression) on the validation split and evaluate on a larger real-world annotated review set.
  - Fine-tune DistilBERT with label smoothing / regularization on real-world Indian e-commerce & fintech reviews (including OTP/UPI terminology).
  - Integrate neural machine translation (`IndicTrans2` / `NLLB-200` inference) upstream so all non-English reviews receive full translations before both Category Classification and Sentiment Analysis.

---

## 13. Setup, Training, Evaluation & API Usage Guide

### 1. Install Dependencies
From the repository root (`vocx AI/`) on Windows PowerShell (runtime dependencies are in `backend/requirements.txt`; `matplotlib` and `pytest` are used for EDA/plots and automated testing):
```powershell
python -m venv venv
venv\Scripts\python.exe -m pip install -r backend/requirements.txt
venv\Scripts\python.exe -m pip install matplotlib pytest
```

### 2. Download Raw Datasets (Required on a Fresh Clone)
Raw datasets are excluded from Git (`backend/ml/category_classification/data/raw/`). Download all three source datasets into `backend/ml/category_classification/data/raw/` before preparing the dataset:

- **Bitext Retail/E-commerce LLM Chatbot Training Dataset** (`bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset`, [link](https://huggingface.co/datasets/bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset)) → `bitext-retail-ecommerce-llm-chatbot-training-dataset.csv`
- **Banking77** (`mteb/banking77`, [link](https://huggingface.co/datasets/mteb/banking77)) → `banking77_train.jsonl`
- **Customer Support Tickets** (`Tobi-Bueck/customer-support-tickets`, [link](https://huggingface.co/datasets/Tobi-Bueck/customer-support-tickets)) → `tobi_tickets_en_4_20k.csv`

Run from the repository root on Windows PowerShell:
```powershell
venv\Scripts\python.exe -c "import pathlib, shutil; from huggingface_hub import hf_hub_download; d = pathlib.Path('backend/ml/category_classification/data/raw'); d.mkdir(parents=True, exist_ok=True); hf_hub_download('bitext/Bitext-retail-ecommerce-llm-chatbot-training-dataset', 'bitext-retail-ecommerce-llm-chatbot-training-dataset.csv', repo_type='dataset', local_dir=str(d)); p1 = hf_hub_download('mteb/banking77', 'train.jsonl', repo_type='dataset', local_dir=str(d)); shutil.move(p1, d / 'banking77_train.jsonl'); p2 = hf_hub_download('Tobi-Bueck/customer-support-tickets', 'dataset-tickets-multi-lang-4-20k.csv', repo_type='dataset', local_dir=str(d)); shutil.move(p2, d / 'tobi_tickets_en_4_20k.csv')"
```
*(Note: Downloading these datasets is subject to each dataset's respective license terms documented in Section 3 and does not waive any attribution, Share-Alike, or Non-Commercial obligations.)*

### 3. Prepare Dataset & Run EDA
From the repository root:
```powershell
$env:PYTHONPATH = "backend"
venv\Scripts\python.exe -m ml.category_classification.src.prepare_dataset
venv\Scripts\python.exe -m ml.category_classification.src.run_eda
```

### 4. Train & Evaluate Models
From the repository root, train the selected **TF-IDF + Logistic Regression** baseline, **optionally** fine-tune **DistilBERT** (only required if you want to compare or reproduce the transformer experiment; **DistilBERT training is optional** for regenerating the selected production TF-IDF + Logistic Regression classifier), and run evaluation:
```powershell
$env:PYTHONPATH = "backend"
venv\Scripts\python.exe -m ml.category_classification.src.train_baseline
# Optional (skip if only regenerating the selected TF-IDF + Logistic Regression model):
# venv\Scripts\python.exe -m ml.category_classification.src.train_distilbert
venv\Scripts\python.exe -m ml.category_classification.src.evaluate_models
```
`evaluate_models` automatically detects whether complete DistilBERT artifacts (`config.json` and `model.safetensors`) exist; if absent, it skips DistilBERT cleanly and exports the trained TF-IDF + Logistic Regression pipeline to `backend/ml/category_classification/artifacts/final/`.

### Load Saved Model in Python (Windows PowerShell)
Ensure `PYTHONPATH` points to `backend` when running from the repository root:
```powershell
$env:PYTHONPATH = "backend"
venv\Scripts\python.exe -c "from ml.category_classification.src.predictor import CategoryClassifier; clf = CategoryClassifier(); print(clf.predict('My package has not arrived yet.'))"
```
Expected output keys: `{'category': 'Delivery', 'primary_category': 'Delivery', 'confidence': 0.9848, ...}`.

### Start FastAPI & Test Endpoints
From the repository root:
```powershell
cd backend
..\venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```
Test prediction in Windows PowerShell (`Invoke-RestMethod`):
```powershell
Invoke-RestMethod -Uri "http://localhost:8000/api/v1/category/classify" -Method Post -ContentType "application/json" -Body '{"text": "I was charged twice for my order."}'
```
Or using `curl.exe`:
```powershell
curl.exe -X POST http://localhost:8000/api/v1/category/classify -H "Content-Type: application/json" -d "{\"text\": \"I was charged twice for my order.\"}"
```

### Run Automated Tests
From the repository root:
```powershell
$env:PYTHONPATH = "backend"
venv\Scripts\pytest.exe backend/tests -v
```
