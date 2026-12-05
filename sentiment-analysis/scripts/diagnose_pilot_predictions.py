"""Read-only full-validation prediction diagnostic for a completed pilot."""
import json
import sys
import time

import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, "scripts")
import train_muril as train

RUN_DIR = "checkpoints/muril/pilot_google_muril-base-cased_1pct_20260927"
OUTPUT = RUN_DIR + "/prediction_diagnostic.json"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val = train.load_split(train.VAL_CSV, "val", seed=42)
    tokenizer = AutoTokenizer.from_pretrained(RUN_DIR + "/best_model")
    model = AutoModelForSequenceClassification.from_pretrained(RUN_DIR + "/best_model").to(device).eval()
    loader = DataLoader(
        train.SentimentDataset(val, tokenizer, 128), batch_size=32,
        shuffle=False, num_workers=0, pin_memory=device.type == "cuda",
    )
    labels, preds, languages = [], [], []
    t0 = time.time()
    with torch.no_grad():
        for batch in loader:
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits
            labels.extend(batch["label"].tolist())
            preds.extend(logits.argmax(dim=-1).cpu().tolist())
            languages.extend(batch["language"])
    elapsed = time.time() - t0
    result = {
        "validation_examples": len(labels),
        "elapsed_seconds": round(elapsed, 3),
        "examples_per_second": round(len(labels) / elapsed, 3),
        "prediction_counts": {str(c): preds.count(c) for c in range(3)},
        "per_language_confusion_matrices": {},
    }
    for lang in train.LANGUAGE_CODES:
        indices = [i for i, item_lang in enumerate(languages) if item_lang == lang]
        result["per_language_confusion_matrices"][lang] = confusion_matrix(
            [labels[i] for i in indices], [preds[i] for i in indices], labels=[0, 1, 2]
        ).tolist()
    with open(OUTPUT, "w", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
