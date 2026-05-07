from transformers import pipeline
from typing import Dict, List
import warnings

warnings.filterwarnings("ignore", message=".*tokenizer parallelism.*")


class ClinicalQA:
    """Question answering over clinical notes.

    Uses extractive QA: the model highlights the span of text
    in the note that answers the question. It can't make up
    information — only point to what's already written.

    This is critical in healthcare: you want the model to
    FIND information, not INVENT it. Hallucinated medication
    names or dosages could be dangerous.

    The model (deepset/roberta-base-squad2) is trained on
    SQuAD 2.0 — a large reading comprehension dataset.
    It works well on clinical text because it learned to
    find answers in complex passages.
    """

    def __init__(self, model_name: str = "deepset/roberta-base-squad2"):
        """Load the QA model.

        Args:
            model_name: Hugging Face model identifier.
                        roberta-base-squad2 is a strong general QA model.
                        ~500MB download on first run.
        """
        print(f"Loading QA model: {model_name}")
        self.qa_pipeline = pipeline(
            "question-answering",
            model=model_name,
        )
        print("QA model loaded.\n")

    def ask(self, question: str, context: str, confidence_threshold: float = 0.01) -> Dict:
        """Ask a question about a clinical note.

        Args:
            question: natural language question
            context: the clinical note text to search
            confidence_threshold: minimum confidence to return an answer.
                                  Set low (0.01) because clinical text is
                                  challenging and we'd rather show a
                                  low-confidence answer than nothing.

        Returns:
            Dict with:
              - answer: the extracted text span
              - confidence: model's confidence (0-1)
              - start: character position in context
              - end: character position in context
              - answerable: whether the model found an answer
        """
        result = self.qa_pipeline(
            question=question,
            context=context,
        )

        answerable = result['score'] >= confidence_threshold

        return {
            'answer': result['answer'] if answerable else "Not found in this note.",
            'confidence': round(result['score'], 3),
            'start': result['start'],
            'end': result['end'],
            'answerable': answerable,
        }
    
    def ask_multiple(self, questions: List[str], context: str) -> List[Dict]:
        """Ask multiple questions about the same note.

        This is the common pattern: given a clinical note,
        extract several structured fields at once.
        """
        results = []
        for question in questions:
            result = self.ask(question, context)
            result['question'] = question
            results.append(result)
        return results
    
# Standard clinical questions — these extract the key fields
# that billing, quality teams, and dashboards need.
STANDARD_CLINICAL_QUESTIONS = [
    "What is the patient's age and gender?",
    "What is the primary diagnosis?",
    "What medications were prescribed?",
    "What procedures were performed or ordered?",
    "What is the follow-up plan?",
    "What are the vital signs?",
    "Is there any mention of mental health concerns?",
]

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize QA engine
    qa = ClinicalQA()

    print("=" * 70)
    print("CLINICAL QUESTION ANSWERING")
    print("=" * 70)

    # Run standard questions on first 3 notes
    for i in range(3):
        row = df.iloc[i]
        expanded = expand_abbreviations(row['text'])

        print(f"\n  {row['note_id']} | {row['department']} | {row['note_type']}")
        print(f"  {'─' * 55}")

        results = qa.ask_multiple(STANDARD_CLINICAL_QUESTIONS, expanded)

        for r in results:
            conf_bar = "█" * int(r['confidence'] * 20)
            status = "✅" if r['answerable'] else "❌"
            print(f"\n    Q: {r['question']}")
            print(f"    {status} A: {r['answer']}")
            print(f"       Confidence: {r['confidence']:.1%} {conf_bar}")

        print(f"\n  {'═' * 55}")

    # Demonstrate custom questions
    print(f"\n{'=' * 70}")
    print("CUSTOM QUESTIONS (ad-hoc queries)")
    print("=" * 70)

    # Ask custom questions about specific notes
    custom_queries = [
        (0, "Is the patient at risk for heart attack?"),
        (1, "Does the patient have suicidal thoughts?"),
        (3, "What type of cancer does the patient have?"),
        (7, "Does the patient drink alcohol?"),
        (8, "What is the patient's A1c level?"),
    ]

    for note_idx, question in custom_queries:
        row = df.iloc[note_idx]
        expanded = expand_abbreviations(row['text'])
        result = qa.ask(question, expanded)

        status = "✅" if result['answerable'] else "❌"
        print(f"\n  [{row['note_id']} {row['department']}]")
        print(f"    Q: {question}")
        print(f"    {status} A: {result['answer']} ({result['confidence']:.1%})")