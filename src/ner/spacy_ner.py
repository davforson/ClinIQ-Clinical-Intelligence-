import spacy
from typing import List, Dict

# ── Load the model ONCE at module level ──
# Loading a spaCy model takes ~1 second.  Load once, reuse everywhere.
nlp = spacy.load("en_core_web_sm")

def extract_entities_spacy(text: str) -> List[Dict]:
    """Extract named entities using spaCy's pre-trained model.

    spaCy's en_core_web_sm recognizes these entity types:
      PERSON    → people's names
      ORG       → organizations
      DATE      → dates and time expressions
      TIME      → times of day
      CARDINAL  → numbers not covered by other types
      ORDINAL   → "first", "second", etc.
      GPE       → countries, cities, states
      QUANTITY  → measurements ("3cm", "50mg")

    For clinical notes, the most useful are DATE, CARDINAL,
    QUANTITY, and PERSON (for physician names).

    Args:
        text: clinical note text (expanded version preferred)

    Returns:
        List of entity dicts matching the same format as rule_based.py
    """
    doc = nlp(text)

    entities = []
    for ent in doc.ents:
        entities.append({
            'entity': ent.text,
            'label': f"SPACY_{ent.label_}",
            'start': ent.start_char,
            'end': ent.end_char,
            'method': 'spacy'
        })
    
    return entities

def display_spacy_analysis(text: str) -> None:
    """Show full spaCy analysis: entities + sentence structure.

    This reveals what spaCy sees in clinical text — and more
    importantly, what it MISSES. This is why we need biomedical
    transformer models for medical entities.
    """
    doc = nlp(text)

    print(f"Sentences detected: {len(list(doc.sents))}")
    print(f"Tokens: {len(doc)}")
    print(f"Entities found: {len(doc.ents)}\n")

    if doc.ents:
        print("  Entities:")
        for ent in doc.ents:
            print(f"    [{ent.label_:12}] \"{ent.text}\"")
    else:
        print("  No entities found (spaCy doesn't know medical terms)")

    # Show what spaCy MISSED that a medical model would catch
    print(f"\n  What spaCy CANNOT detect in clinical text:")
    print(f"    → Drug names (metoprolol, sertraline, etc.)")
    print(f"    → Disease names (hypertension, diabetes, etc.)")
    print(f"    → Symptoms (chest pain, dyspnea, etc.)")
    print(f"    → This is why we need biomedical NER (next section)")


if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Show spaCy analysis for first 2 notes
    for i in range(2):
        row = df.iloc[i]
        expanded = expand_abbreviations(row['text'])

        print("=" * 70)
        print(f"NOTE: {row['note_id']} | {row['department']}")
        print("=" * 70)
        display_spacy_analysis(expanded)
        print()