"""
audit_all_raw_datasets.py
-------------------------
Performs a comprehensive, read-only audit of all 6 raw sentiment analysis datasets:
Hindi, Marathi, Bengali, Telugu, Tamil, and English.

Rules:
- Read-only inspection.
- Zero modifications to raw data.
- UTF-8 safe console output.
"""

import sys
import os
from pathlib import Path
from collections import Counter
import xml.etree.ElementTree as ET
import pandas as pd

# Safe UTF-8 console output for Windows terminals
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def audit_hindi():
    print("=" * 80)
    print("LANGUAGE: HINDI (IIT Patna Product Reviews)")
    print("=" * 80)
    hindi_dir = RAW_DIR / "hindi"
    all_files = [str(p.relative_to(hindi_dir)) for p in hindi_dir.rglob("*") if p.is_file()]
    print(f"Files found in {hindi_dir.name}/: {all_files}")

    xml_path = hindi_dir / "extracted" / "ReviewSentimentDataset-SentenceClassification" / "ReviewSentimentDataset-SentenceClassification.xml"
    if not xml_path.exists():
        print(f"ERROR: XML file not found at {xml_path}")
        return

    tree = ET.parse(xml_path)
    root = tree.getroot()
    records = []
    for sentence in root.findall("sentence"):
        s_id = sentence.attrib.get("id")
        polarity = sentence.attrib.get("polarity")
        t_elem = sentence.find("text")
        text = t_elem.text if t_elem is not None else None
        records.append({"id": s_id, "polarity": polarity, "text": text})

    total_rows = len(records)
    labels = [r["polarity"] for r in records]
    label_counts = Counter(labels)
    missing_text = sum(1 for r in records if r["text"] is None or len(r["text"].strip()) == 0)
    missing_label = sum(1 for r in records if r["polarity"] is None or len(r["polarity"].strip()) == 0)
    valid_texts = [r["text"].strip() for r in records if r["text"] is not None and len(r["text"].strip()) > 0]
    duplicate_texts = sum(c - 1 for c in Counter(valid_texts).values() if c > 1)

    print(f"Format: XML (UTF-8 encoded)")
    print(f"Total rows: {total_rows}")
    print(f"Fields: 'id' (attr), 'polarity' (attr), '<text>' (child tag)")
    print(f"Text field: '<text>' | Label field: 'polarity'")
    print(f"Label counts: {dict(label_counts)}")
    print(f"Missing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts}")
    print("Official splits: None (single XML dataset)")

    # Sample texts
    print("\nSample records:")
    for lbl in ["positive", "neutral", "negative", "conflict"]:
        samples = [r["text"].strip() for r in records if r["polarity"] == lbl and r["text"]][:3]
        print(f"  [{lbl}]:")
        for s in samples:
            print(f"    - {s[:90]}...")

    devanagari = sum(sum(1 for c in t if '\u0900' <= c <= '\u097F') for t in valid_texts)
    total_chars = sum(len(t) for t in valid_texts)
    print(f"Script: Devanagari Hindi ({(devanagari/total_chars)*100:.1f}% characters)")
    print(f"Domain: Customer product reviews (electronics, cameras, phones)")
    print(f"Domain mismatch: None — directly aligns with customer feedback.")
    print()


def audit_marathi():
    print("=" * 80)
    print("LANGUAGE: MARATHI (L3Cube-MahaSent-MD)")
    print("=" * 80)
    marathi_dir = RAW_DIR / "marathi"
    all_files = [p.name for p in marathi_dir.iterdir() if p.is_file()]
    print(f"Files found in {marathi_dir.name}/: {all_files}")

    split_files = {
        "train": marathi_dir / "MahaSent_All_Train.csv",
        "val": marathi_dir / "MahaSent_All_Val.csv",
        "test": marathi_dir / "MahaSent_All_Test.csv"
    }

    dfs = {}
    for split_name, fpath in split_files.items():
        if fpath.exists():
            df = pd.read_csv(fpath)
            dfs[split_name] = df
            print(f"Split {split_name:<5} ({fpath.name}): {len(df):,} rows")

    df_all = pd.concat(dfs.values(), ignore_index=True)
    total_rows = len(df_all)
    label_counts = Counter(df_all["label"].tolist())
    missing_text = df_all["text"].isna().sum() + (df_all["text"].dropna().astype(str).str.strip() == "").sum()
    missing_label = df_all["label"].isna().sum()
    duplicate_texts = df_all["text"].duplicated().sum()

    print(f"Format: CSV (UTF-8 encoded)")
    print(f"Total rows (All splits combined): {total_rows:,}")
    print(f"Columns: {list(df_all.columns)}")
    print(f"Text field: 'text' | Label field: 'label'")
    print(f"Label counts: {dict(label_counts)}")
    print(f"Missing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts:,}")
    print("Official splits: Yes (Train 48,114 / Val 6,000 / Test 6,750)")

    print("\nSample records:")
    for lbl, name in [(-1, "Negative"), (0, "Neutral"), (1, "Positive")]:
        samples = df_all[df_all["label"] == lbl]["text"].dropna().head(3).tolist()
        print(f"  [{lbl} - {name}]:")
        for s in samples:
            print(f"    - {s.strip()[:90]}...")

    valid_texts = df_all["text"].dropna().astype(str).tolist()
    devanagari = sum(sum(1 for c in t if '\u0900' <= c <= '\u097F') for t in valid_texts)
    total_chars = sum(len(t) for t in valid_texts)
    print(f"Script: Devanagari Marathi ({(devanagari/total_chars)*100:.1f}% characters)")
    print(f"Domain: Multi-domain (Movie reviews, Twitter reactions, TV subtitles, Political tweets)")
    print(f"Domain mismatch: Documented limitation — conversational/social media rather than pure customer feedback.")
    print()


def audit_bengali():
    print("=" * 80)
    print("LANGUAGE: BENGALI (SentNoB)")
    print("=" * 80)
    bengali_dir = RAW_DIR / "bengali"
    all_files = [p.name for p in bengali_dir.iterdir() if p.is_file()]
    print(f"Files found in {bengali_dir.name}/: {all_files}")

    split_files = {
        "train": bengali_dir / "Train.csv",
        "val": bengali_dir / "Val.csv",
        "test": bengali_dir / "Test.csv"
    }

    dfs = {}
    for split_name, fpath in split_files.items():
        if fpath.exists():
            df = pd.read_csv(fpath)
            dfs[split_name] = df
            print(f"Split {split_name:<5} ({fpath.name}): {len(df):,} rows")

    df_all = pd.concat(dfs.values(), ignore_index=True)
    total_rows = len(df_all)
    label_counts = Counter(df_all["Label"].tolist())
    missing_text = df_all["Data"].isna().sum() + (df_all["Data"].dropna().astype(str).str.strip() == "").sum()
    missing_label = df_all["Label"].isna().sum()
    duplicate_texts = df_all["Data"].duplicated().sum()

    print(f"Format: CSV (UTF-8 encoded)")
    print(f"Total rows (All splits combined): {total_rows:,}")
    print(f"Columns: {list(df_all.columns)}")
    print(f"Text field: 'Data' | Label field: 'Label'")
    print(f"Label counts: {dict(label_counts)}")
    print(f"Missing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts:,}")
    print("Official splits: Yes (Train 12,575 / Val 1,567 / Test 1,586)")

    print("\nSample records:")
    for lbl, name in [(0, "Neutral"), (1, "Positive"), (2, "Negative")]:
        samples = df_all[df_all["Label"] == lbl]["Data"].dropna().head(3).tolist()
        print(f"  [{lbl} - {name}]:")
        for s in samples:
            print(f"    - {s.strip()[:90]}...")

    valid_texts = df_all["Data"].dropna().astype(str).tolist()
    bengali_chars = sum(sum(1 for c in t if '\u0980' <= c <= '\u09FF') for t in valid_texts)
    total_chars = sum(len(t) for t in valid_texts)
    print(f"Script: Eastern Nagari Bengali ({(bengali_chars/total_chars)*100:.1f}% characters)")
    print(f"Domain: Social-media user comments (YouTube, Facebook, news across 13 topics)")
    print(f"Domain mismatch: Documented limitation — social media discourse rather than product reviews.")
    print()


def audit_telugu():
    print("=" * 80)
    print("LANGUAGE: TELUGU (TEL-NLP / Telugu_Sentiment)")
    print("=" * 80)
    telugu_dir = RAW_DIR / "telugu"
    all_files = [p.name for p in telugu_dir.iterdir() if p.is_file()]
    print(f"Files found in {telugu_dir.name}/: {all_files}")

    split_files = {
        "train": telugu_dir / "Sentiment_train.csv",
        "val": telugu_dir / "Sentiment_valid.csv",
        "test": telugu_dir / "Sentiment_test.csv"
    }

    dfs = {}
    for split_name, fpath in split_files.items():
        if fpath.exists():
            df = pd.read_csv(fpath)
            dfs[split_name] = df
            print(f"Split {split_name:<5} ({fpath.name}): {len(df):,} rows")

    df_all = pd.concat(dfs.values(), ignore_index=True)
    total_rows = len(df_all)
    label_counts = Counter(df_all["Sentiment"].tolist())
    missing_text = df_all["Sentence"].isna().sum() + (df_all["Sentence"].dropna().astype(str).str.strip() == "").sum()
    missing_label = df_all["Sentiment"].isna().sum()
    duplicate_texts = df_all["Sentence"].duplicated().sum()

    print(f"Format: CSV (UTF-8 encoded)")
    print(f"Total rows (All splits combined): {total_rows:,}")
    print(f"Columns: {list(df_all.columns)}")
    print(f"Text field: 'Sentence' | Label field: 'Sentiment'")
    print(f"Label counts: {dict(label_counts)}")
    print(f"Missing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts:,}")
    print("Official splits: Yes (Train 24,599 / Val 3,510 / Test 7,033)")

    print("\nSample records:")
    for lbl in ["neg", "neutral", "pos"]:
        samples = df_all[df_all["Sentiment"] == lbl]["Sentence"].dropna().head(3).tolist()
        print(f"  [{lbl}]:")
        for s in samples:
            print(f"    - {s.strip()[:90]}...")

    valid_texts = df_all["Sentence"].dropna().astype(str).tolist()
    telugu_chars = sum(sum(1 for c in t if '\u0C00' <= c <= '\u0C7F') for t in valid_texts)
    total_chars = sum(len(t) for t in valid_texts)
    print(f"Script: Telugu script ({(telugu_chars/total_chars)*100:.1f}% characters)")
    print(f"Domain: News articles & public commentary (sports, politics, cinema, local news)")
    print(f"Domain mismatch: Documented limitation — news discourse rather than customer feedback.")
    print()


def audit_tamil():
    print("=" * 80)
    print("LANGUAGE: TAMIL (Tamil_first_ready_for_sentiment)")
    print("=" * 80)
    tamil_dir = RAW_DIR / "tamil"
    all_files = [p.name for p in tamil_dir.iterdir() if p.is_file()]
    print(f"Files found in {tamil_dir.name}/: {all_files}")

    fpath = tamil_dir / "Tamil_first_ready_for_sentiment.csv"
    if not fpath.exists():
        print(f"ERROR: File not found at {fpath}")
        return

    # Inspect delimiter and load
    df = pd.read_csv(fpath, sep="\t", header=None, names=["raw_label", "text"], on_bad_lines="skip")
    df["raw_label"] = df["raw_label"].astype(str).str.strip()

    total_rows = len(df)
    label_counts = Counter(df["raw_label"].tolist())
    missing_text = df["text"].isna().sum() + (df["text"].dropna().astype(str).str.strip() == "").sum()
    missing_label = df["raw_label"].isna().sum()
    duplicate_texts = df["text"].duplicated().sum()

    print(f"Format: TSV / Tab-delimited (labeled as .csv, UTF-8 encoded)")
    print(f"Total rows: {total_rows:,}")
    print(f"Columns: ['raw_label', 'text'] (no header row in raw file)")
    print(f"Text field: 'text' (2nd col) | Label field: 'raw_label' (1st col)")
    print(f"Unique raw labels ({len(label_counts)} classes):")
    for lbl, cnt in label_counts.most_common():
        pct = (cnt / total_rows) * 100
        print(f"  - '{lbl}': {cnt:,} ({pct:.2f}%)")

    print(f"\nMissing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts:,}")
    print("Official splits: None present locally (single unpartitioned file)")

    # Sample records per label
    print("\nSample records for each label:")
    for lbl in list(label_counts.keys()):
        samples = df[df["raw_label"] == lbl]["text"].dropna().head(3).tolist()
        print(f"  [{lbl}]:")
        for s in samples:
            print(f"    - {str(s).strip()[:90]}...")

    # Language and script analysis
    valid_texts = df["text"].dropna().astype(str).tolist()
    tamil_chars = sum(sum(1 for c in t if '\u0B80' <= c <= '\u0BFF') for t in valid_texts)
    latin_chars = sum(sum(1 for c in t if 'a' <= c.lower() <= 'z') for t in valid_texts)
    total_chars = sum(len(t) for t in valid_texts)

    tamil_script_lines = sum(1 for t in valid_texts if any('\u0B80' <= c <= '\u0BFF' for c in t))
    latin_script_lines = sum(1 for t in valid_texts if any('a' <= c.lower() <= 'z' for c in t))

    print(f"\nScript Analysis:")
    print(f"  - Latin/Roman characters  : {latin_chars:,} ({(latin_chars/total_chars)*100:.2f}%)")
    print(f"  - Tamil Unicode characters: {tamil_chars:,} ({(tamil_chars/total_chars)*100:.2f}%)")
    print(f"  - Sentences with Latin    : {latin_script_lines:,} ({(latin_script_lines/len(valid_texts))*100:.2f}%)")
    print(f"  - Sentences with Tamil    : {tamil_script_lines:,} ({(tamil_script_lines/len(valid_texts))*100:.2f}%)")
    print(f"  -> Nature: Predominantly Romanized Tamil (Tanglish: Tamil written in Latin script) with heavy code-mixing.")
    print(f"Domain: YouTube trailer/movie comments and social media discourse.")
    print(f"Domain mismatch: High — social media YouTube comments in Tanglish vs. customer support feedback.")
    print(f"Class Analysis:")
    print(f"  - Positive: Present ({label_counts.get('Positive', 0):,})")
    print(f"  - Negative: Present ({label_counts.get('Negative', 0):,})")
    print(f"  - Neutral : ABSENT! (No 'Neutral' label exists; instead contains 'Mixed_feelings', 'unknown_state', 'not-Tamil')")
    print()


def audit_english():
    print("=" * 80)
    print("LANGUAGE: ENGLISH (Yelp Review Full)")
    print("=" * 80)
    english_dir = RAW_DIR / "english"
    all_files = [p.name for p in english_dir.iterdir() if p.is_file()]
    print(f"Files found in {english_dir.name}/: {all_files}")

    split_files = {
        "train": english_dir / "train-00000-of-00001.parquet",
        "test": english_dir / "test-00000-of-00001.parquet"
    }

    dfs = {}
    for split_name, fpath in split_files.items():
        if fpath.exists():
            df = pd.read_parquet(fpath)
            dfs[split_name] = df
            print(f"Split {split_name:<5} ({fpath.name}): {len(df):,} rows")

    df_all = pd.concat(dfs.values(), ignore_index=True)
    total_rows = len(df_all)
    label_counts = Counter(df_all["label"].tolist())
    missing_text = df_all["text"].isna().sum() + (df_all["text"].dropna().astype(str).str.strip() == "").sum()
    missing_label = df_all["label"].isna().sum()
    print("Checking duplicate texts across 700,000 records...")
    duplicate_texts = df_all["text"].duplicated().sum()

    print(f"Format: Apache Parquet (columnar, compressed, UTF-8 text)")
    print(f"Total rows (Train + Test combined): {total_rows:,}")
    print(f"Columns: {list(df_all.columns)}")
    print(f"Text field: 'text' | Label field: 'label'")
    print(f"Original 5-star label counts (0=1 star, 1=2 stars, 2=3 stars, 3=4 stars, 4=5 stars):")
    for lbl in sorted(label_counts.keys()):
        stars = lbl + 1
        cnt = label_counts[lbl]
        pct = (cnt / total_rows) * 100
        print(f"  - Raw label {lbl} ({stars} Star{'s' if stars > 1 else ''}): {cnt:,} ({pct:.2f}%)")

    print(f"Missing text: {missing_text} | Missing labels: {missing_label} | Duplicate texts: {duplicate_texts:,}")
    print("Official splits: Yes (Train 650,000 / Test 50,000; balanced 1:1:1:1:1)")

    print("\nSample records for each rating:")
    for lbl in sorted(label_counts.keys()):
        samples = df_all[df_all["label"] == lbl]["text"].dropna().head(2).tolist()
        print(f"  [Raw {lbl} -> {lbl+1} Star]:")
        for s in samples:
            clean_s = s.replace("\n", " ").strip()
            print(f"    - {clean_s[:90]}...")

    print(f"\nScript: Standard English Latin orthography.")
    print(f"Domain: Yelp customer reviews (restaurants, local businesses, services, automotive, clinics).")
    print(f"Domain mismatch: None — perfectly matches VOCX AI customer feedback objective.")
    print()


def main():
    print("#" * 80)
    print("MEMBER 4: SENTIMENT ANALYSIS — COMPLETE RAW DATASET AUDIT")
    print("#" * 80)
    print()
    audit_hindi()
    audit_marathi()
    audit_bengali()
    audit_telugu()
    audit_tamil()
    audit_english()


if __name__ == "__main__":
    main()
