# src/classification/combined_classifier.py
# =============================================
# Combined Clinical Classification Engine
#
# Runs rule-based, TF-IDF, and zero-shot classifiers
# and merges results with majority voting.
# =============================================

import pandas as pd
from typing import Dict
from collections import Counter

from src.classification.urgency_rules import classify_urgency
from src.classification.tfidf_classifier import ClinicalTextClassifier, create_training_data
from src.classification.zero_shot import ZeroShotClinicalClassifier


class ClinicalClassifier:
    """Combined clinical classifier engine.

    Merges results from three approaches:
      1. Rule-based (regex keyword patterns)
      2. TF-IDF + Logistic Regression (trained ML model)
      3. Zero-shot transformer (no training data needed)

    Conflict resolution: majority voting.
    If all three disagree, use zero-shot (most contextually aware).
    """

    def __init__(self):
        """Initialize all three classifier components."""
        print("Initializing Combined Clinical Classifier Engine")
        print("-" * 50)

        # Rule-based needs no initialization (it's just functions)

        # TF-IDF needs training data before it can predict
        self.tfidf_classifier = ClinicalTextClassifier()
        texts, labels = create_training_data()
        self.tfidf_classifier.train(texts, labels)
        print("TF-IDF classifier trained.\n")

        # Zero-shot downloads model on first run
        self.zero_shot_classifier = ZeroShotClinicalClassifier()

        print("All classifier components ready.\n")

    def classify_note(self, text: str) -> Dict:
        """Run all three classifiers and return merged result.

        Args:
            text: clinical note text (expanded version)

        Returns:
            Dict with:
              - final_label: merged prediction
              - rule_based: rule-based prediction
              - tfidf: TF-IDF prediction
              - zero_shot: zero-shot prediction
              - agreement: how many methods agreed
        """
        # Run all three
        rule_result = classify_urgency(text)
        tfidf_result = self.tfidf_classifier.predict(text)
        zs_result = self.zero_shot_classifier.classify_urgency(text)

        rule_label = rule_result['level']           # 'level', not 'label'
        tfidf_label = tfidf_result['predicted_label']
        zs_label = zs_result['level']

        # Majority voting
        final_label = self._majority_vote(rule_label, tfidf_label, zs_label)

        # Count how many agreed with final
        labels = [rule_label, tfidf_label, zs_label]
        agreement = labels.count(final_label)

        return {
            'final_label': final_label,
            'rule_based': rule_label,
            'tfidf': tfidf_label,
            'zero_shot': zs_label,
            'agreement': agreement,
            'rule_confidence': rule_result['confidence'],
            'tfidf_confidence': tfidf_result['confidence'],
            'zs_confidence': zs_result['confidence'],
        }

    def _majority_vote(self, rule_label: str, tfidf_label: str, zs_label: str) -> str:
        """Merge labels using majority voting.

        If 2 or 3 methods agree → use that label.
        If all three disagree → use zero-shot (most contextually aware).
        """
        labels = [rule_label, tfidf_label, zs_label]
        counts = Counter(labels)

        for label, count in counts.items():
            if count >= 2:
                return label

        # All three disagree — trust zero-shot
        return zs_label


def process_all_notes(classifier_engine: ClinicalClassifier, df: pd.DataFrame) -> pd.DataFrame:
    """Process all clinical notes through the combined classifier.

    Returns a DataFrame with one row per NOTE (not per entity —
    classification labels the whole note, not individual words).
    """
    from src.preprocessing.abbreviations import expand_abbreviations

    all_results = []

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        result = classifier_engine.classify_note(expanded)

        all_results.append({
            'note_id': row['note_id'],
            'patient_id': row['patient_id'],
            'department': row['department'],
            'note_type': row['note_type'],
            'final_label': result['final_label'],
            'rule_based': result['rule_based'],
            'tfidf': result['tfidf'],
            'zero_shot': result['zero_shot'],
            'agreement': result['agreement'],
        })

    return pd.DataFrame(all_results)


if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes

    df = load_clinical_notes()

    # Initialize combined engine
    classifier_engine = ClinicalClassifier()

    # Process all notes
    print("Processing all clinical notes...\n")
    results_df = process_all_notes(classifier_engine, df)

    # ── COMPARISON TABLE ──
    print("=" * 70)
    print("CLASSIFICATION COMPARISON — ALL THREE METHODS")
    print("=" * 70)

    for _, row in results_df.iterrows():
        level = row['final_label']
        indicator = {"CRITICAL": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}[level]

        print(f"\n  {indicator} {row['note_id']} | {row['department']:<15} → {level} "
              f"(agreement: {row['agreement']}/3)")
        print(f"     Rule-based: {row['rule_based']:<10}  "
              f"TF-IDF: {row['tfidf']:<10}  "
              f"Zero-shot: {row['zero_shot']:<10}")

    # ── SUMMARY ──
    print(f"\n{'=' * 70}")
    print("SUMMARY")
    print("=" * 70)
    print(f"\nFinal label distribution:")
    for label, count in results_df['final_label'].value_counts().items():
        print(f"  {label:<12} {count} notes")

    print(f"\nAgreement levels:")
    for level, count in results_df['agreement'].value_counts().sort_index().items():
        print(f"  {level}/3 agreed:  {count} notes")

    # Save to CSV
    results_df.to_csv("data/processed/classifications.csv", index=False)
    print(f"\nResults saved to data/processed/classifications.csv")