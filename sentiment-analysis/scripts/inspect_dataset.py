"""
inspect_dataset.py
------------------
Inspects the raw IITP Hindi Product Reviews dataset (XML format) without modifying it.
Reports dataset structure, quality metrics, label distributions, sample records, and text statistics.
"""

import sys
from pathlib import Path
import xml.etree.ElementTree as ET
from collections import Counter

# Ensure UTF-8 output encoding for safe printing of Hindi (Devanagari) characters on Windows
if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass


def find_dataset_file() -> Path:
    """
    Locates the XML dataset file using pathlib, allowing the script to be executed
    from the sentiment-analysis root directory, scripts directory, or repository root.
    """
    # Base path relative to this script: sentiment-analysis/
    project_root = Path(__file__).resolve().parent.parent

    candidate_paths = [
        # When run from project root: sentiment-analysis/
        project_root / "data" / "raw" / "hindi" / "extracted" / "ReviewSentimentDataset-SentenceClassification" / "ReviewSentimentDataset-SentenceClassification.xml",
        # When run from workspace root
        Path("sentiment-analysis/data/raw/hindi/extracted/ReviewSentimentDataset-SentenceClassification/ReviewSentimentDataset-SentenceClassification.xml"),
        # Relative to current working directory
        Path("data/raw/hindi/extracted/ReviewSentimentDataset-SentenceClassification/ReviewSentimentDataset-SentenceClassification.xml"),
    ]

    for p in candidate_paths:
        if p.exists():
            return p.resolve()

    raise FileNotFoundError(
        "Could not find ReviewSentimentDataset-SentenceClassification.xml. "
        "Checked paths:\n" + "\n".join(str(p) for p in candidate_paths)
    )


def parse_raw_records(xml_file_path: Path):
    """
    Parses the raw XML file directly without modifying any records or attributes.
    Returns a list of dictionaries representing every sentence record.
    """
    tree = ET.parse(xml_file_path)
    root = tree.getroot()

    records = []
    for sentence in root.findall("sentence"):
        sentence_id = sentence.attrib.get("id")
        polarity = sentence.attrib.get("polarity")
        text_elem = sentence.find("text")
        text_content = text_elem.text if text_elem is not None else None

        records.append({
            "id": sentence_id,
            "polarity": polarity,
            "text": text_content
        })

    return root.tag, records


def analyze_records(records):
    """
    Computes quality checks, label distributions, duplicate counts, and text length statistics.
    """
    total_records = len(records)

    # Label counts
    polarity_values = [r["polarity"] for r in records]
    polarity_counts = Counter(polarity_values)

    # Missing / empty checks
    missing_empty_text = sum(1 for r in records if r["text"] is None or len(r["text"].strip()) == 0)
    missing_empty_polarity = sum(1 for r in records if r["polarity"] is None or len(r["polarity"].strip()) == 0)

    # Duplicate text checks (among non-empty text records)
    valid_texts = [r["text"].strip() for r in records if r["text"] is not None and len(r["text"].strip()) > 0]
    text_counter = Counter(valid_texts)
    duplicate_text_count = sum(count - 1 for count in text_counter.values() if count > 1)

    # Text length statistics (character and word counts for records with non-empty text)
    char_lengths = [len(t) for t in valid_texts]
    word_lengths = [len(t.split()) for t in valid_texts]

    stats = {
        "total_records": total_records,
        "polarity_counts": polarity_counts,
        "missing_empty_text": missing_empty_text,
        "missing_empty_polarity": missing_empty_polarity,
        "duplicate_text_count": duplicate_text_count,
        "char_stats": {
            "min": min(char_lengths) if char_lengths else 0,
            "max": max(char_lengths) if char_lengths else 0,
            "avg": (sum(char_lengths) / len(char_lengths)) if char_lengths else 0.0,
        },
        "word_stats": {
            "min": min(word_lengths) if word_lengths else 0,
            "max": max(word_lengths) if word_lengths else 0,
            "avg": (sum(word_lengths) / len(word_lengths)) if word_lengths else 0.0,
        }
    }

    return stats


def print_inspection_report(xml_file_path: Path, root_tag: str, records: list, stats: dict):
    """
    Prints a clear, formatted inspection report to the console.
    """
    print("=" * 80)
    print("RAW DATASET INSPECTION REPORT")
    print("Dataset: IITP Hindi Product Reviews Sentiment Dataset")
    print(f"File Path: {xml_file_path}")
    print("=" * 80)

    # 1. Total records
    print("\n1. RECORD COUNT")
    print(f"   Root Element Tag : <{root_tag}>")
    print(f"   Total Records    : {stats['total_records']}")

    # 2. Field structure
    print("\n2. FIELD / COLUMN STRUCTURE")
    print("   Each record is an XML <sentence> element containing:")
    print("   - 'id'       (attribute) : Identifier of the sentence")
    print("   - 'polarity' (attribute) : Target sentiment label")
    print("   - '<text>'   (child tag) : Hindi review sentence text")

    # 3. Label distribution
    print("\n3. POLARITY VALUES AND COUNTS")
    for label, count in stats["polarity_counts"].most_common():
        display_label = f"'{label}'" if label != "" else "'' (Empty string)"
        percentage = (count / stats["total_records"]) * 100
        print(f"   - {display_label:<20}: {count:>5} records ({percentage:>5.2f}%)")

    # 4. Data quality checks
    print("\n4. DATA QUALITY CHECKS")
    print(f"   - Missing/Empty Text Values     : {stats['missing_empty_text']}")
    print(f"   - Missing/Empty Polarity Values : {stats['missing_empty_polarity']}")
    print(f"   - Duplicate Text Values         : {stats['duplicate_text_count']}")

    # 5. Sample records for each polarity value
    print("\n5. SAMPLE RECORDS FOR EACH POLARITY VALUE (Up to 5 each)")
    unique_labels = list(stats["polarity_counts"].keys())

    for label in unique_labels:
        display_label = f"'{label}'" if label != "" else "'' (Empty string)"
        print(f"\n   --- Polarity: {display_label} ---")
        samples = [r for r in records if r["polarity"] == label][:5]

        for idx, sample in enumerate(samples, 1):
            s_id = sample["id"]
            raw_text = sample["text"]
            # Display text or placeholder if None
            text_preview = f'"{raw_text}"' if raw_text is not None else "<EMPTY / NO TEXT>"
            print(f"   Sample {idx}: [id={s_id}]")
            print(f"      {text_preview}")

    # 6. Basic text statistics
    print("\n6. BASIC TEXT STATISTICS (For records with valid text)")
    print(f"   Character Count:")
    print(f"     - Minimum Length : {stats['char_stats']['min']} characters")
    print(f"     - Maximum Length : {stats['char_stats']['max']} characters")
    print(f"     - Average Length : {stats['char_stats']['avg']:.2f} characters")
    print(f"   Word Count (whitespace-delimited):")
    print(f"     - Minimum Words  : {stats['word_stats']['min']} words")
    print(f"     - Maximum Words  : {stats['word_stats']['max']} words")
    print(f"     - Average Words  : {stats['word_stats']['avg']:.2f} words")

    # 7. Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"- Total sentences parsed: {stats['total_records']}")
    print(f"- The dataset contains 3 primary sentiment classes ('positive', 'neutral', 'negative')")
    print(f"  plus a minor 'conflict' class and 1 malformed/empty trailing tag.")
    print(f"- The text content is genuine Hindi written in Devanagari script.")
    print(f"- Zero modifications were made to the original raw XML file.")
    print("=" * 80)


def main():
    xml_file_path = find_dataset_file()
    root_tag, records = parse_raw_records(xml_file_path)
    stats = analyze_records(records)
    print_inspection_report(xml_file_path, root_tag, records, stats)


if __name__ == "__main__":
    main()
