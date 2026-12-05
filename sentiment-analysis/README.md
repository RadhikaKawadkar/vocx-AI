# VOCX AI — Member 4: Sentiment Analysis Module

## 1. Project Purpose
This module implements **Member 4 (Sentiment Analysis)** for the **VOCX AI** multilingual customer-feedback intelligence pipeline:

```
Customer Feedback (en/hi/mr/bn/ta/te)
  → Member 1: Language Detection
  → Member 2: Translation to English
  → Member 3: Category Classification
  → Member 4: Sentiment Analysis (this module — English input)
  → Dashboard
```

Per [DECISIONS_sentiment.md](docs/DECISIONS_sentiment.md) (`DECISION-000`), the production sentiment classifier is **English-only** and consumes the translated English text produced by Member 2. It does **not** natively classify regional Indic languages (`hi`, `mr`, `bn`, `ta`, `te`) without upstream translation.

---

## 2. Model Architecture
- **Base Model:** `roberta-base` (`RobertaForSequenceClassification`, 12 layers, 768 hidden size, 3 output classes)
- **Tokenizer:** `RobertaTokenizerFast` (BPE, `vocab_size=50265`)
- **Max Sequence Length:** `128` tokens (`truncation=True`)
- **Saved Checkpoint (Frozen v1):** `checkpoints/roberta/yelp_english_roberta_base_1epoch_20260928_210911/model/`
  - `model.safetensors` (~498.6 MB, tracked via Git LFS)
  - `config.json` (includes `id2label` / `label2id`)
  - `tokenizer.json`, `tokenizer_config.json`

A classical baseline (`TfidfVectorizer` + `LinearSVC`) is also preserved in `checkpoints/baseline/yelp_tfidf_linear_svc/`. Historical multilingual MuRIL experiments (`checkpoints/muril/`) are superseded and excluded from production handoff.

---

## 3. Dataset Used
- **Corpus:** Yelp Review Full (`yelp_review_full`)
- **Verified Split Contract** (see [qc_audit_report.json](data/processed/logs/qc_audit_report.json)):
  - **Train:** `584,978` records (40.0% Negative / 20.0% Neutral / 40.0% Positive)
  - **Validation:** `64,998` records (stratified 10% split from deduplicated training pool, `seed=42`)
  - **Test:** `50,000` records (official Yelp test split, untouched)
- **5-to-3 Star Mapping:** 1–2 stars → `0` (Negative), 3 stars → `1` (Neutral), 4–5 stars → `2` (Positive).

---

## 4. Preprocessing
Inference applies the exact conservative normalization used during training (`normalize_text()` in `predict.py` and `scripts/preprocess_english.py`):
1. Decode HTML entities (`html.unescape`)
2. Strip residual HTML tags (`<[^>]+>`)
3. Mask URLs (`https?://...` or `www....`) with `[URL]`
4. Apply Unicode `NFC` normalization
5. Collapse repeated whitespace/newlines to a single space and strip leading/trailing whitespace

Casing, punctuation, contractions, digits, and emojis are preserved.

---

## 5. Label Mapping

| ID | Label | Description |
| :---: | :---: | :--- |
| `0` | `Negative` | Dissatisfaction, complaints, bugs, refund/delivery failures |
| `1` | `Neutral` | Factual statements, status inquiries, ordinary/mixed-without-polarity text |
| `2` | `Positive` | Satisfaction, appreciation, praise, recommendations |

---

## 6. Training Configuration
Trained via `scripts/train_roberta_final.py` on an NVIDIA GeForce RTX 3050 6GB Laptop GPU:
- **Epochs:** `1` (`36,562` optimizer steps)
- **Batch Size / Grad Accum:** `8` / `2` (effective batch size `16`)
- **Optimizer / LR:** `AdamW`, `lr = 2e-5`, `weight_decay = 0.01`, linear warmup `0`, `max_grad_norm = 1.0`
- **Precision:** `fp16` mixed precision
- **Seed:** `42`

---

## 7. Evaluation Results (Measured on Official Yelp Splits)

From `checkpoints/roberta/yelp_english_roberta_base_1epoch_20260928_210911/final_results.json`:

| Model | Split | Accuracy | Macro-F1 | Weighted-F1 | Neg F1 | Neu F1 | Pos F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| TF-IDF + LinearSVC (Baseline) | Test (`50,000`) | 79.57% | 73.89% | 78.75% | 85.95% | 49.58% | 86.15% |
| **RoBERTa-base (v1)** | Val (`64,998`) | 83.38% | 79.04% | 82.97% | 88.59% | 59.39% | 89.13% |
| **RoBERTa-base (v1)** | **Test (`50,000`)** | **83.21%** | **78.78%** | **82.79%** | **88.58%** | **58.76%** | **89.00%** |

---

## 8. Preliminary Indian Customer Feedback Evaluation (Simulated Translation)
An independent read-only evaluation was conducted on **120** realistic Indian customer reviews (20 each for English, Hindi, Marathi, Bengali, Tamil, Telugu) across shopping, food delivery, restaurants, hotels, and customer support:
- **Overall Accuracy:** **85.00%** (102 / 120)
- **Macro-F1:** **83.83%** | **Weighted-F1:** **84.46%**
- **Per-Class F1:** Negative `84.00%`, **Neutral `71.19%`**, Positive `96.30%`

> **Important Limitation:** Non-English reviews (`hi`, `mr`, `bn`, `ta`, `te`) were evaluated using **manually prepared English translations** as a simulation. These numbers do **not** reflect the accuracy or noise of Member 2's live translation module.

---

## 9. Known Weaknesses
1. **Low Neutral Recall (`54.68%` on Yelp Test; `58.33%` on Indian-120):** Due to unweighted training on a 40/20/40 class distribution, Neutral is under-predicted. Post-hoc Neutral logit-bias tuning (`+0.05` to `+0.30`) was tested and rejected because it degraded Indian-120 Macro-F1 (`-1.50 pp`) and Accuracy (`-1.67 pp`).
2. **False-Negative Bias on Factual Delivery & Support Updates:** In the 120-review Indian evaluation, 15 of 18 errors were Neutral→Negative misclassifications—specifically factual delivery confirmations (*"The parcel arrived this afternoon"*) and support/warranty status updates (*"Asked about warranty..."*). Downstream escalation rules should not treat every `"Negative"` prediction without checking urgency/keywords.
3. **Domain & Translation Dependency:** The model was trained on Yelp reviews (restaurants/local services) and requires clean English input from Member 2.

---

## 10. How to Load the Model
Ensure the checkpoint directory exists at:
```
sentiment-analysis/checkpoints/roberta/yelp_english_roberta_base_1epoch_20260928_210911/model/
```
(Or set the `VOCX_SENTIMENT_MODEL_DIR` environment variable to its path.)

```python
from predict import load_model

# Loads and caches the model once (uses CUDA if available, else CPU)
predictor = load_model()
# Or force CPU:
# predictor = load_model(device="cpu")
```

---

## 11. How to Run Predictions (CLI)

```bash
# Default (auto-selects CUDA if available, else CPU)
python predict.py "The app is great and delivery was super fast!"

# Force CPU
python predict.py --device cpu "Parcel arrived this afternoon."
```

---

## 12. Integration Handoff Guide

### Input Contract
- **Type:** `str` (non-empty English text, ideally the translated English output from Member 2).
- **Length:** Automatically truncated at `128` RoBERTa tokens.

### Output Contract
`predict_sentiment(text)` returns a Python `dict`:
```json
{
  "sentiment": "Positive",
  "confidence": 0.885421,
  "probabilities": {
    "Negative": 0.002145,
    "Neutral": 0.112434,
    "Positive": 0.885421
  }
}
```
- `sentiment`: `"Negative" | "Neutral" | "Positive"`
- `confidence`: `float` in `[0.0, 1.0]` (probability of the predicted class)
- `probabilities`: `dict[str, float]` summing to `~1.0`

### Importing in Another Python Module
```python
from predict import predict_sentiment

try:
    result = predict_sentiment(translated_english_text)
except TypeError as exc:
    # Input was not a str (e.g., None or int)
    ...
except ValueError as exc:
    # Input was empty/whitespace-only after normalization
    ...
except FileNotFoundError as exc:
    # Checkpoint directory or model.safetensors missing
    ...
```

---

## 13. Dependencies & Setup Instructions

```bash
cd sentiment-analysis
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

# Run standalone verification tests
python tests/test_predict.py
```

Required packages (see `requirements.txt`): `torch>=2.0.0`, `transformers>=4.35.0`, `safetensors>=0.4.0`, `tokenizers>=0.15.0`, `numpy>=1.24.0`.
