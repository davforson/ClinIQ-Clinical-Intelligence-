import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from typing import Dict, List, Tuple

class ClinicalTextClassifier:
    """TF-IDF + Logistic Regression classifier for clinical notes.

    The Pipeline object chains two steps:
      1. TfidfVectorizer: text → numbers (TF-IDF matrix)
      2. LogisticRegression: numbers → predicted label

    Using a Pipeline ensures the vectorizer is always fit
    on training data only (prevents data leakage — a common
    bug where test data influences training).
    """

    def __init__(self):
        """Build the classification pipeline.

        TfidfVectorizer parameters explained:
          max_features=5000   → keep only top 5000 words by TF-IDF score.
                                Reduces noise from rare words.
          ngram_range=(1,2)   → consider single words AND two-word phrases.
                                "chest pain" as a phrase is more meaningful
                                than "chest" and "pain" separately.
          min_df=2            → ignore words that appear in fewer than 2 docs.
                                Single-occurrence words are usually noise.
          max_df=0.95         → ignore words that appear in >95% of docs.
                                These are effectively stopwords.
          sublinear_tf=True   → use log(1 + TF) instead of raw TF.
                                Prevents very frequent words from dominating.
        
        LogisticRegression parameters:
          max_iter=1000       → enough iterations to converge.
          class_weight='balanced' → adjusts for imbalanced classes.
                                If 80% of notes are ROUTINE, the model
                                would otherwise just predict ROUTINE always.
                                'balanced' upweights rare classes.
        """

        self.pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(
                max_features= 5000,
                ngram_range=(1,2),
                min_df=2,
                max_df=0.95,
                sublinear_tf=True
            )),
            ('clf', LogisticRegression(
                max_iter=1000,
                class_weight='balanced',
                random_state=42
            ))
        ])

        self.is_trained = False

    def train(self, texts: List[str], labels: List[str]) -> Dict:
        """Train the classifier on labeled examples.

        Args:
            texts: list of clinical note texts
            labels: list of labels ("CRITICAL", "URGENT", "ROUTINE")

        Returns:
            Dict with training metrics (cross-validation scores)
        """
        self.pipeline.fit(texts, labels)
        self.is_trained = True

        # Cross-validate for a better accuracy estimate
        scores = cross_val_score(self.pipeline, texts, labels, cv=min(5, len(texts)), scoring='accuracy')

        return {
            'accuracy_mean': round(scores.mean(), 3),
            'accuracy_std': round(scores.std(), 3),
            'num_training_examples': len(texts),
            'classes': list(set(labels))
        }
    
    def predict(self, text: str) -> Dict:
        """Classify a single clinical note.

        Returns predicted label + probability for each class.
        The probabilities tell you HOW CONFIDENT the model is.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        
        label = self.pipeline.predict([text])[0]
        probabilities = self.pipeline.predict_proba([text])[0]
        class_names = self.pipeline.classes_

        probs_dict = {name: round(prob, 3) for name, prob in zip(class_names, probabilities)}

        return {
            "predicted_label": label,
            "confidence": round(max(probabilities), 3),
            "probabilities": probs_dict
        }
    
    def get_important_features(self, top_n: int = 10) -> Dict[str, List[Tuple[str, float]]]:
        """Show the most important words for each class.
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call train() first.")
        
        vectorizer = self.pipeline.named_steps['tfidf']
        classifier = self.pipeline.named_steps['clf']
        feature_names = vectorizer.get_feature_names_out()

        important_features = {}
        for i, class_name in enumerate(classifier.classes_):
            coefficients = classifier.coef_[i] if len(classifier.classes_) > 2 else classifier.coef_[0]
            if len(classifier.classes_) == 2 and i == 0:
                coefficients = -coefficients  # flip for binary case

            top_indices = np.argsort(coefficients)[-top_n:][::-1]
            important_features[class_name] = [
                (feature_names[idx], round(coefficients[idx], 3))
                for idx in top_indices
            ]

        return important_features
    

def create_training_data() -> Tuple[List[str], List[str]]:
    """Create labeled training examples for the urgency classifier.

    In a real company, these labels come from:
      1. Historical data (notes already labeled by triage nurses)
      2. Clinician review (doctors label a sample of notes)
      3. Rule-based bootstrap (use rules to auto-label, then
         have humans correct mistakes)

    We create synthetic labeled examples here. In production,
    you'd need 500+ examples per class for good performance.
    These 30 examples are enough to demonstrate the approach
    but too few for production accuracy.
    """
    examples = [
        # CRITICAL examples
        ("Patient presenting with acute STEMI, hemodynamically unstable, cath lab activated",
         "CRITICAL"),
        ("34 year old female admitted with suicidal ideation and plan, placed on 1:1 observation",
         "CRITICAL"),
        ("Patient found unresponsive, code blue called, CPR initiated",
         "CRITICAL"),
        ("Acute respiratory failure requiring emergent intubation and mechanical ventilation",
         "CRITICAL"),
        ("Patient with active GI hemorrhage, hemoglobin dropping, massive transfusion protocol initiated",
         "CRITICAL"),
        ("Septic shock with lactic acidosis, started on vasopressors and broad spectrum antibiotics",
         "CRITICAL"),
        ("Acute stroke symptoms, tPA administered within window, neuro ICU admission",
         "CRITICAL"),
        ("Patient with anaphylactic reaction to medication, epinephrine administered",
         "CRITICAL"),
        ("Psychotic episode with command auditory hallucinations telling patient to harm others",
         "CRITICAL"),
        ("Intentional overdose of acetaminophen, NAC protocol initiated, psychiatry consulted",
         "CRITICAL"),

        # URGENT examples
        ("COPD exacerbation with worsening dyspnea, started on BiPAP and IV steroids, admit to medicine",
         "URGENT"),
        ("Acute pancreatitis with lipase 1842, NPO, aggressive IV hydration, pain management",
         "URGENT"),
        ("New onset atrial fibrillation with rapid ventricular response, rate control initiated",
         "URGENT"),
        ("Fall with head laceration requiring sutures, CT head negative, discharge with precautions",
         "URGENT"),
        ("Poorly controlled diabetes A1c 9.8, medication non-adherence, adding semaglutide",
         "URGENT"),
        ("Acute kidney injury with creatinine rising from baseline, nephrology consulted",
         "URGENT"),
        ("Patient with alcohol use disorder requesting detox, started on CIWA protocol",
         "URGENT"),
        ("DVT diagnosed on ultrasound, started on anticoagulation, outpatient follow up",
         "URGENT"),
        ("Pneumonia with fever and elevated white count, started on antibiotics, admit for observation",
         "URGENT"),
        ("Post-surgical wound infection, cultures obtained, IV antibiotics started",
         "URGENT"),

        # ROUTINE examples
        ("Annual wellness visit, no acute complaints, labs ordered, preventive screenings up to date",
         "ROUTINE"),
        ("Follow up visit for well controlled hypertension, medication refill, return in 6 months",
         "ROUTINE"),
        ("Stable type 2 diabetes, A1c 6.5, continue current regimen, routine labs in 3 months",
         "ROUTINE"),
        ("Post operative follow up day 14, wound healing well, staples removed, return to activities",
         "ROUTINE"),
        ("Well child visit, growth and development normal, vaccinations administered per schedule",
         "ROUTINE"),
        ("Routine colonoscopy screening, no polyps found, repeat in 10 years",
         "ROUTINE"),
        ("Medication management visit, stable on current psychiatric medications, continue same",
         "ROUTINE"),
        ("Physical therapy progress note, patient meeting goals, continue current exercise program",
         "ROUTINE"),
        ("Routine prenatal visit, fetal heart tones present, growth appropriate for gestational age",
         "ROUTINE"),
        ("Annual eye exam, no diabetic retinopathy, stable prescription, return in 12 months",
         "ROUTINE"),
    ]

    texts = [ex[0] for ex in examples]
    labels = [ex[1] for ex in examples]
    return texts, labels


if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    # ── Step 1: Create training data and train ──
    print("=" * 70)
    print("TF-IDF CLINICAL TEXT CLASSIFIER")
    print("=" * 70)

    texts, labels = create_training_data()
    classifier = ClinicalTextClassifier()
    metrics = classifier.train(texts, labels)

    print(f"\nTraining complete:")
    print(f"  Examples: {metrics['num_training_examples']}")
    print(f"  Classes: {metrics['classes']}")
    print(f"  Cross-val accuracy: {metrics['accuracy_mean']:.1%} ± {metrics['accuracy_std']:.1%}")

    # ── Step 2: Show what the model learned ──
    print(f"\nMost important features per class:")
    features = classifier.get_important_features(top_n=8)
    for class_name, feats in features.items():
        print(f"\n  {class_name}:")
        for word, weight in feats:
            bar = "█" * int(abs(weight) * 5)
            print(f"    {word:<25} {weight:+.3f} {bar}")

    # ── Step 3: Classify our actual clinical notes ──
    print(f"\n{'=' * 70}")
    print("CLASSIFYING CLINICAL NOTES")
    print("=" * 70)

    df = load_clinical_notes()
    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        result = classifier.predict(expanded)

        level = result['predicted_label']
        indicator = {"CRITICAL": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}[level]

        print(f"\n  {indicator} {row['note_id']} | {row['department']:<15} → {level} "
              f"(conf: {result['confidence']:.0%})")
        probs = result['probabilities']
        print(f"     Probs: CRITICAL={probs.get('CRITICAL',0):.0%}  "
              f"URGENT={probs.get('URGENT',0):.0%}  "
              f"ROUTINE={probs.get('ROUTINE',0):.0%}")
