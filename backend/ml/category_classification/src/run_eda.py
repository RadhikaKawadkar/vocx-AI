"""
Exploratory Data Analysis (EDA) Script for VOCX AI Category Classification.

Generates visualizations and summary statistics from the cleaned dataset:
1. Category distribution & sample counts per category
2. Review text length distribution (word & character counts)
3. Most frequent informative words by category
4. Dataset source composition & class imbalance analysis
"""

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from .config import CATEGORIES, EDA_OUTPUT_DIR, PROCESSED_DATA_DIR
from .preprocessing import simple_tokenize


# Exclude standard stop words plus Bitext synthetic colloquial profanity noise
_EDA_EXCLUDE_WORDS = set(ENGLISH_STOP_WORDS) | {
    "fucking", "fuckinmg", "fuck", "want", "need", "help", "like", "know",
    "could", "would", "please", "got", "wanna", "gonna", "ya", "ur", "im",
    "id", "u", "hi", "hello", "dear", "customer", "support", "assistance",
}


def run_eda(
    processed_dir: Path = PROCESSED_DATA_DIR,
    output_dir: Path = EDA_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Generate EDA plots and structured statistical summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(processed_dir / "cleaned_dataset.csv")

    df["char_len"] = df["clean_text"].astype(str).str.len()
    df["word_len"] = df["clean_text"].astype(str).str.split().str.len()

    plt.rcParams.update({"figure.dpi": 140, "axes.edgecolor": "#cbd5e1"})
    palette = {
        "Payment": "#6366f1",
        "Delivery": "#0ea5e9",
        "Refund": "#f59e0b",
        "Technical": "#ef4444",
        "Login": "#10b981",
    }

    # 1. Category Distribution
    counts = [int((df["category"] == c).sum()) for c in CATEGORIES]
    total = len(df)
    pcts = [round((cnt / total) * 100, 2) for cnt in counts]

    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(CATEGORIES, counts, color=[palette[c] for c in CATEGORIES], edgecolor="#1e293b", linewidth=0.6)
    for bar, cnt, pct in zip(bars, counts, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 90,
            f"{cnt:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Category Distribution in Cleaned Dataset (N = {:,})".format(total), fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Samples")
    ax.set_ylim(0, max(counts) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(output_dir / "category_distribution.png")
    plt.close(fig)

    # 2. Review Text Length Distribution (Word Count Histogram + Boxplot)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for cat in CATEGORIES:
        sub_lens = df[df["category"] == cat]["word_len"]
        axes[0].hist(sub_lens, bins=25, alpha=0.45, label=cat, color=palette[cat], density=True)
    axes[0].set_title("Word Length Density by Category", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Density")
    axes[0].set_xlim(0, 50)
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    box_data = [df[df["category"] == cat]["word_len"].values for cat in CATEGORIES]
    bp = axes[1].boxplot(box_data, tick_labels=CATEGORIES, patch_artist=True, showfliers=False)
    for patch, cat in zip(bp["boxes"], CATEGORIES):
        patch.set_facecolor(palette[cat])
        patch.set_alpha(0.75)
    axes[1].set_title("Word Count Spread per Category (outliers hidden)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Word Count")
    axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "text_length_distribution.png")
    plt.close(fig)

    # 3. Top Frequent Informative Words by Category
    top_words_summary: Dict[str, list] = {}
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    for idx, cat in enumerate(CATEGORIES):
        ax = axes_flat[idx]
        tokens = []
        for txt in df[df["category"] == cat]["clean_text"]:
            tokens.extend([t for t in simple_tokenize(str(txt)) if t not in _EDA_EXCLUDE_WORDS and len(t) > 1])
        top12 = Counter(tokens).most_common(12)
        top_words_summary[cat] = [{"word": w, "count": int(c)} for w, c in top12]

        words = [w for w, _ in reversed(top12)]
        freqs = [c for _, c in reversed(top12)]
        ax.barh(words, freqs, color=palette[cat], alpha=0.88)
        ax.set_title(f"Top Words: {cat}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Frequency", fontsize=8)
        ax.tick_params(axis="both", labelsize=8)
        ax.grid(axis="x", alpha=0.3)

    axes_flat[-1].axis("off")
    fig.suptitle("Most Frequent Informative Tokens by Category", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_dir / "top_words_by_category.png")
    plt.close(fig)

    # 4. Source Dataset Composition per Category
    sources = sorted(df["source_dataset"].unique())
    src_colors = {"bitext_retail_ecommerce": "#4f46e5", "banking77": "#14b8a6", "tobi_support_tickets": "#f97316"}
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    bottom = np.zeros(len(CATEGORIES))
    for src in sources:
        vals = np.array([int(((df["category"] == c) & (df["source_dataset"] == src)).sum()) for c in CATEGORIES])
        ax.bar(CATEGORIES, vals, bottom=bottom, label=src, color=src_colors.get(src, "#64748b"))
        bottom += vals
    ax.set_title("Dataset Source Composition & Class Imbalance", fontsize=12, fontweight="bold")
    ax.set_ylabel("Number of Samples")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_dir / "source_composition_by_category.png")
    plt.close(fig)

    # Compile quantitative stats
    length_stats = {}
    for cat in CATEGORIES:
        sub = df[df["category"] == cat]
        length_stats[cat] = {
            "count": int(len(sub)),
            "percentage": round((len(sub) / total) * 100, 2),
            "word_len_mean": round(float(sub["word_len"].mean()), 2),
            "word_len_median": round(float(sub["word_len"].median()), 2),
            "word_len_p95": round(float(sub["word_len"].quantile(0.95)), 2),
            "char_len_mean": round(float(sub["char_len"].mean()), 2),
        }

    eda_summary = {
        "total_samples": total,
        "imbalance_ratio_max_to_min": round(max(counts) / min(counts), 2),
        "overall_word_len_mean": round(float(df["word_len"].mean()), 2),
        "overall_word_len_p95": round(float(df["word_len"].quantile(0.95)), 2),
        "overall_word_len_max": int(df["word_len"].max()),
        "category_stats": length_stats,
        "top_words_by_category": top_words_summary,
    }
    with open(output_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    return eda_summary


if __name__ == "__main__":
    res = run_eda()
    print(json.dumps(res, indent=2))
