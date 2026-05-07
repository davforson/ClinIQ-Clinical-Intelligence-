from transformers import pipeline, AutoTokenizer, AutoModelForTokenClassification
from typing import List, Dict
import warnings

warnings.filterwarnings("ignore", message=".*tokenizer parallelism.*")

class BiomedicalNER:
    """
    Biomedical Named Entity Recognition using transformers.

    Uses the d4data/biomedical-ner-all model, which is trained
    on multiple biomedical NER datasets and recognizes:
      - Disease_disorder
      - Medication
      - Sign_symptom
      - Diagnostic_procedure
      - Lab_value
      - Biological_structure
      - Severity
      - Age, Sex, Duration, Frequency

    The model is downloaded on first use (~500MB) and cached
    in ~/.cache/huggingface/ for subsequent runs.
    """
    def __init__(self, model_name: str = "d4data/biomedical-ner-all"):
        """Initialize the NER pipeline.

        Args:
            model_name: Hugging Face model identifier.
                        Default is a strong biomedical NER model.
                        Alternatives:
                          "samrawal/bert-base-uncased_clinical-ner"
                          "alvaroalon2/biobert_diseases_ner"
        """
        print(f"Loading biomedical NER model: {model_name}")
        print("(First run downloads ~500MB — subsequent runs use cache)")

        # aggregation_strategy="simple" merges B-Disease + I-Disease
        # tokens into a single entity span like "Type 2 Diabetes"
        # instead of returning ["Type", "2", "Diabetes"] separately.

        self.ner_pipeline = pipeline(
            "ner",
            model = model_name,
            aggregation_strategy = "simple"
        )

        print("Model loaded successfully.\n")

    def extract_entities(self, text: str, confidence_threshold: float = 0.5) -> List[Dict]:
        """Extract biomedical entities from clinical text.

        Args:
            text: clinical note text (expanded version preferred)
            confidence_threshold: minimum confidence score (0-1) to keep
                                an entity. Lower = more entities but
                                more noise. Higher = fewer but more
                                reliable. 0.5 is a good default.

        Returns:
            List of entity dicts with: entity, label, start, end,
            confidence, method
        """
        # Transformer models have a maximum input length (typically 512 tokens).
        # Clinical notes can exceed this. We handle it by chunking.
        if len(text) > 2000:
            return self._extract_from_long_text(text, confidence_threshold)
        
        raw_entities = self.ner_pipeline(text)

        entities = []
        for ent in raw_entities:
            if ent['score'] >= confidence_threshold:
                entities.append({
                    'entity': ent['word'].strip(),
                    'label': ent['entity_group'],
                    'start': ent['start'],
                    'end': ent['end'],
                    'confidence': round(ent['score'], 3),
                    'method': 'transformer'
                })

        return entities
    

    def _extract_from_long_text(self, text: str, confidence_threshold: float = 0.5) -> List[Dict]:
        """Handle texts longer than the model's max input length.

        Strategy: Split text into overlapping chunks, run NER on each,
        then merge results. Overlap prevents entities at chunk
        boundaries from being cut in half.

        This is a common pattern when using transformer models on
        long documents — you'll see it in production systems everywhere.
        """
        chunk_size = 1500
        overlap = 200
        all_entities = []

        for start in range(0, len(text), chunk_size - overlap):
            chunk = text[start: start + chunk_size]
            raw_entities = self.ner_pipeline(chunk)

            for ent in raw_entities:
                if ent['score'] >= confidence_threshold:
                    all_entities.append({
                        'entity': ent['word'].strip(),
                        'label': ent['entity_group'],
                        'start': ent['start'] + start,  # adjust position to full text
                        'end': ent['end'] + start,
                        'confidence': round(ent['score'], 3),
                        'method': 'transformer',
                    })

        return self._deduplicate_overlapping(all_entities)
    
    
    def deduplicate_overlapping(self, entities: List[Dict]) -> List[Dict]:
        """Remove duplicate entities from overlapping chunks.

        When two chunks overlap, the same entity might be detected twice.
        We keep the one with higher confidence.
        """
        if not entities:
            return entities

        entities.sort(key=lambda e: (e['start'], -e['confidence']))
        deduplicated = [entities[0]]

        for ent in entities[1:]:
            prev = deduplicated[-1]

            # Check if the two entities overlap
            overlap_start = max(ent['start'], prev['start'])
            overlap_end = min(ent['end'], prev['end'])

            if overlap_end > overlap_start:
                # Keep the higher confidence one
                if ent['confidence'] > prev['confidence']:
                    deduplicated[-1] = ent

            else:
                deduplicated.append(ent)

        return deduplicated
    

def display_transformer_entities(entities: List[Dict]) -> None:
    """Pretty-print transformer NER results with confidence scores."""
    print(f"Found {len(entities)} entities:\n")

    # Group by label
    by_label = {}
    for e in entities:
        label = e['label']
        if label not in by_label:
            by_label[label] = []
        by_label[label].append(e)

    for label, ents in sorted(by_label.items()):
        print(f"  {label}:")
        for e in ents:
            conf_bar = "█" * int(e['confidence'] * 10)
            print(f"    → \"{e['entity']}\"  (conf: {e['confidence']:.1%} {conf_bar})")
    print()


if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize the model (downloads on first run)
    bio_ner = BiomedicalNER()

    # Process first 3 notes
    for i in range(3):
        row = df.iloc[i]
        expanded = expand_abbreviations(row['text'])

        print("=" * 70)
        print(f"NOTE: {row['note_id']} | {row['department']} | {row['note_type']}")
        print("=" * 70)

        entities = bio_ner.extract_entities(expanded)
        display_transformer_entities(entities)


        


