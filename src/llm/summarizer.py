from transformers import pipeline
from typing import List, Dict
import warnings
import textwrap

warnings.filterwarnings("ignore", message=".*tokenizer parallelism.*")

class ClinicalSummarizer:
    """Generates clinical note summaries using transformer LLMs.

    Supports multiple summary types:
      - Nursing handoff (plain English, actionable)
      - Billing summary (diagnosis-focused, structured)
      - Patient-friendly (no jargon, simple language)

    The model runs LOCALLY — no data is sent to any API.
    This is critical for HIPAA compliance in healthcare.
    """
    def __init__(self, model_name: str = "Falconsai/text_summarization"):
        """Load the summarization model.

        We use Falconsai/text_summarization as default because:
          - Much smaller (~250MB vs 1.6GB for BART-large)
          - Runs faster on CPU
          - Good enough quality for demonstration

        For production, use "facebook/bart-large-cnn" (better quality
        but slower and larger).

        Args:
            model_name: Hugging Face model identifier
        """
        print(f"Loading summarization model: {model_name}")
        self.summarizer = pipeline(
            "summarization",
            model=model_name,
        )
        print("Summarization model loaded.\n")

    def summarize_note(self, text: str, max_length: int = 150, min_length: int = 40) -> str:
        """Generate a basic summary of a clinical note.

        Args:
            text: clinical note text (expanded version preferred)
            max_length: maximum tokens in summary
            min_length: minimum tokens in summary

        Returns:
            Summary string
        """
        # Truncate input if too long for the model (most models cap at 1024 tokens)
        # Rough estimate: 1 token ≈ 4 characters
        max_input_chars = 3500
        if len(text) > max_input_chars:
            text = text[:max_input_chars]

        result = self.summarizer(
            text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,  # deterministic output (no randomness)
        )

        return result[0]['summary_text']
    
    def nursing_handoff_summary(self, text: str) -> Dict:
        """Generate a nursing handoff summary.

        Nursing handoff is when one nurse transfers care of a patient
        to the next nurse (e.g., at shift change). They need:
          1. Who is this patient and why are they here?
          2. What's being done for them right now?
          3. What needs to happen next?

        We prepend a prompt-like instruction to guide the model.
        This is a form of PROMPT ENGINEERING for local models.
        """
        # Prepend context to guide the summary focus
        prompted_text = (
            "Summarize for nursing handoff including diagnosis, "
            "current treatment, follow-up plan: " + text
        )

        summary = self.summarize_note(prompted_text, max_length=120, min_length=30)

        return {
            'summary': summary,
            'type': 'nursing_handoff',
            'word_count': len(summary.split(" "))
        }
    
    def billing_summary(self, text: str) -> Dict:
        """Generate a billing-focused summary.

        Billing teams need:
          - Primary diagnosis
          - Procedures performed
          - Medications prescribed
          - Length of stay (if applicable)
        """
        prompted_text = (
            "Extract primary diagnosis, procedures, and medications "
            "from this clinical note: " + text
        )

        summary = self.summarize_note(prompted_text, max_length=100, min_length=25)

        return {
            'summary': summary,
            'type': 'billing',
            'word_count': len(summary.split()),
        }
    
    def patient_friendly_summary(self, text: str) -> Dict:
        """Generate a patient-friendly summary.

        Patient portals (like MyChart) show visit summaries.
        These must be in simple, non-medical language that
        a patient with no medical training can understand.
        """
        prompted_text = (
            "Explain in simple language that a patient can understand "
            "what happened during this visit: " + text
        )

        summary = self.summarize_note(prompted_text, max_length=130, min_length=30)

        return {
            'summary': summary,
            'type': 'patient_friendly',
            'word_count': len(summary.split()),
        }
    
def display_summary(note_id: str, department: str, summary_result: Dict) -> None:
    """Pretty-print a summary with word wrapping."""
    wrapped = textwrap.fill(summary_result['summary'], width=65)
    print(f"    [{summary_result['type']}] ({summary_result['word_count']} words):")
    for line in wrapped.split('\n'):
        print(f"      {line}")


if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize summarizer
    summarizer = ClinicalSummarizer()

    print("=" * 70)
    print("CLINICAL NOTE SUMMARIZATION")
    print("=" * 70)

    # Summarize first 5 notes with all three summary types
    for i in range(5):
        row = df.iloc[i]
        expanded = expand_abbreviations(row['text'])

        print(f"\n  {row['note_id']} | {row['department']} | {row['note_type']}")
        print(f"  Original length: {len(expanded.split())} words")
        print()

        # Generate all three summary types
        nursing = summarizer.nursing_handoff_summary(expanded)
        display_summary(row['note_id'], row['department'], nursing)
        print()

        billing = summarizer.billing_summary(expanded)
        display_summary(row['note_id'], row['department'], billing)
        print()

        patient = summarizer.patient_friendly_summary(expanded)
        display_summary(row['note_id'], row['department'], patient)

        print(f"\n  {'─' * 60}")