from transformers import pipeline
from typing import Dict, List
import warnings

warnings.filterwarnings("ignore", message=".*tokenizer parallelism.*")

class ZeroShotClinicalClassifier:
    """Zero-shot classifier for clinical notes.

    Uses the facebook/bart-large-mnli model, which was trained
    on natural language inference (NLI) — the task of determining
    whether one sentence ENTAILS another.

    For classification, it reformulates the problem:
      Text:      "Patient with acute MI, hemodynamically unstable"
      Candidate: "This text is about a critical medical emergency"
      Model asks: Does the text ENTAIL the candidate?
      Answer:    Yes (high probability) → label = CRITICAL

    It does this for each candidate label and picks the highest.
    """
    def __init__(self, model_name: str = "facebook/bart-large-mnli"):
        """Load the zero-shot classification model.

        First run downloads ~1.6GB. Cached after that.
        """
        print(f"Loading zero-shot model: {model_name}")
        print("(First run downloads ~1.6GB — subsequent runs use cache)")
        self.classifier = pipeline(
            "zero-shot-classification",
            model=model_name,
        )
        print("Model loaded.\n")

    def classify_urgency(self, text: str) -> Dict:
        """Classify note urgency with zero training data.

        The candidate_labels are plain English descriptions.
        You can change these to ANYTHING without retraining.
        """
        result = self.classifier(
            text,
            candidate_labels=[
                "critical medical emergency requiring immediate intervention",
                "urgent medical condition requiring prompt attention",
                "routine clinical visit or stable follow-up",
            ],
        )

        # Map verbose labels back to short codes
        label_map = {
            "critical medical emergency requiring immediate intervention": "CRITICAL",
            "urgent medical condition requiring prompt attention": "URGENT",
            "routine clinical visit or stable follow-up": "ROUTINE",
        }

        top_label = label_map[result['labels'][0]]
        top_score = result['scores'][0]

        return {
            'level': top_label,
            'confidence': round(top_score, 3),
            'all_scores': {
                label_map[label]: round(score, 3)
                for label, score in zip(result['labels'], result['scores'])
            },
        }
    
    def classify_mental_health_risk(self, text: str) -> Dict:
        """Detect mental health concerns in clinical notes.

        This is the classifier that catches patients falling
        through the cracks — suicidal ideation mentioned in
        a cardiology note, depression noted during a diabetes visit.
        """
        result = self.classifier(
            text,
            candidate_labels = [
                "patient expressing suicidal thoughts or self-harm",
                "patient showing signs of depression or anxiety",
                "patient with substance abuse or addiction concerns",
                "no mental health concerns mentioned"
            ]
        )

        return {
            'top_concern': result['labels'][0],
            'confidence': round(result['scores'][0], 3),
            'all_scores':{
                label: round(score,3) 
                for label, score in zip(result['labels'], result['scores'])
            }
        }
    
    def classify_outcome_sentiment(self, text: str) -> Dict:
        """Determine if the patient's trajectory is positive or negative.

        "Patient improved, ambulating independently" → IMPROVING
        "Patient declining despite treatment" → DECLINING
        """
        result = self.classifier(
            text,
            candidate_labels=[
                "patient condition is improving or stable",
                "patient condition is worsening or declining",
                "patient condition is mixed or uncertain",
            ],
        )

        label_map = {
            "patient condition is improving or stable": "IMPROVING",
            "patient condition is worsening or declining": "DECLINING",
            "patient condition is mixed or uncertain": "MIXED",
        }

        return {
            'trajectory': label_map[result['labels'][0]],
            'confidence': round(result['scores'][0], 3),
            'all_scores': {
                label_map[label]: round(score, 3)
                for label, score in zip(result['labels'], result['scores'])
            },
        }
    
if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize (downloads model on first run)
    zs = ZeroShotClinicalClassifier()

    print("=" * 70)
    print("ZERO-SHOT CLASSIFICATION — NO TRAINING DATA NEEDED")
    print("=" * 70)

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])

        # Run all three classifiers
        urgency = zs.classify_urgency(expanded)
        mental = zs.classify_mental_health_risk(expanded)
        outcome = zs.classify_outcome_sentiment(expanded)

        level = urgency['level']
        indicator = {"CRITICAL": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}[level]

        print(f"\n  {row['note_id']} | {row['department']}")
        print(f"    {indicator} Urgency:  {level} ({urgency['confidence']:.0%})")
        print(f"    🧠 Mental:   {mental['top_concern'][:50]} ({mental['confidence']:.0%})")
        print(f"    📈 Outcome:  {outcome['trajectory']} ({outcome['confidence']:.0%})")