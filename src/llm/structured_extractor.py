import re
import json
from typing import Dict, List, Optional
from src.llm.qa_engine import ClinicalQA
from src.ner.rule_based import extract_entities_rule_based

class ClinicalStructuredExtractor:
    """Extracts structured data from clinical notes.

    Combines two approaches:
      1. QA-based: asks targeted questions to extract specific fields
         (age, gender, primary diagnosis, follow-up plan)
      2. NER-based: extracts lists of entities by type
         (all medications, all diagnoses, all symptoms)

    The output is a single JSON-like dict that downstream systems
    (billing, dashboards, compliance) can consume directly.

    WHY NOT JUST USE NER?
      NER gives you a flat list: ["metoprolol", "50mg", "hypertension"]
      But it doesn't tell you that "50mg" belongs to "metoprolol".
      QA can answer "What dose of metoprolol?" → "50mg"
      Together they give you both entity lists AND relationships.

    WHY NOT JUST USE QA?
      QA extracts one answer per question. If the note mentions
      5 medications, you'd need to know to ask about each one.
      NER finds ALL medications without knowing how many exist.
    """

    def __init__(self):
        """Initialize QA and NER components."""
        print("Initializing Structured Data Extractor")
        print("-" * 45)
        self.qa = ClinicalQA()
        # Rule-based NER is fast and doesn't need a model load.
        # For production, you'd also use the transformer NER here.
        print("Structured extractor ready.\n")

    def extract(self, text: str) -> Dict:
        """Extract structured data from a clinical note.

        Args:
            text: clinical note text (expanded version preferred)

        Returns:
            Dict with structured fields:
              - demographics: age, gender
              - diagnoses: list of conditions mentioned
              - medications: list of drugs mentioned
              - symptoms: list of symptoms mentioned
              - procedures: list of procedures mentioned
              - vitals: extracted vital signs
              - plan: treatment plan
              - follow_up: follow-up instructions
        """
        # ── QA-based extraction for specific fields ─
        demographics = self._extract_demographics(text)
        plan = self._extract_plan(text)
        follow_up = self._extract_follow_up(text)

        # ── NER-based extraction for entity lists ──
        entities = extract_entities_rule_based(text)
        medications = self._collect_entities(entities, ['DRUG', 'DRUG_DOSAGE'])
        diagnoses = self._collect_entities(entities, ['DISEASE'])
        symptoms = self._collect_entities(entities, ['SYMPTOM'])
        procedures = self._collect_entities(entities, ['PROCEDURE'])
        vitals = self._collect_entities(entities, ['VITAL_BP', 'VITAL_HR',
                                                     'VITAL_TEMP', 'VITAL_O2'])
        lab_values = self._collect_entities(entities, ['LAB_VALUE'])

        return {
            'demographics': demographics,
            'diagnoses': diagnoses,
            'medications': medications,
            'symptoms': symptoms,
            'procedures': procedures,
            'vitals': vitals,
            'lab_values': lab_values,
            'plan': plan,
            'follow_up': follow_up,
        }
    
    def _extract_demographics(self, text: str) -> Dict:
        """Extract patient age and gender using QA."""
        age_result = self.qa.ask("How old is the patient?", text)
        gender_result = self.qa.ask("What is the patient's gender or sex?", text)

        # Try to parse numeric age from the answer
        age_num = None
        if age_result['answerable']:
            age_match = re.search(r'(\d{1,3})', age_result['answer'])
            if age_match:
                age_num = int(age_match.group(1))

        return {
            'age': age_num,
            'age_raw': age_result['answer'] if age_result['answerable'] else None,
            'gender': gender_result['answer'] if gender_result['answerable'] else None
        }
    
    def _extract_plan(self, text: str) -> Optional[str]:
        """Extract the treatment plan using QA."""
        result = self.qa.ask("What is the treatment plan?", text)
        return result['answer'] if result['answerable'] else None

    def _extract_follow_up(self, text: str) -> Optional[str]:
        """Extract follow-up instructions using QA."""
        result = self.qa.ask("What are the follow-up instructions?", text)
        return result['answer'] if result['answerable'] else None
    
    def _collect_entities(self, entities: List[Dict], labels: List[str]) -> List[str]:
        """Collect unique entity texts matching the given labels.

        Deduplicates by lowercased text to avoid
        "Hypertension" and "hypertension" appearing as separate entries.
        """
        seen = set()
        collected = []
        for e in entities:
            if e['label'] in labels:
                key = e['entity'].lower()
                if key not in seen:
                    seen.add(key)
                    collected.append(e['entity'])
        return collected
    
    def to_json(self, extracted: Dict, indent: int = 2) -> str:
        """Convert extracted data to formatted JSON string.

        This is the output format that billing systems,
        dashboards, and APIs consume.
        """
        return json.dumps(extracted, indent=indent, default=str)
    

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize extractor
    extractor = ClinicalStructuredExtractor()

    print("=" * 70)
    print("STRUCTURED DATA EXTRACTION FROM CLINICAL NOTES")
    print("=" * 70)

    # Extract structured data from first 5 notes
    for i in range(5):
        row = df.iloc[i]
        expanded = expand_abbreviations(row['text'])

        print(f"\n{'─' * 70}")
        print(f"  {row['note_id']} | {row['department']} | {row['note_type']}")
        print(f"{'─' * 70}")

        extracted = extractor.extract(expanded)

        # Display as formatted JSON
        print(extractor.to_json(extracted))

    # ── Show the business value ──
    print(f"\n{'=' * 70}")
    print("AGGREGATED INSIGHTS (what dashboards consume)")
    print("=" * 70)

    # Extract all notes and aggregate
    all_diagnoses = []
    all_medications = []
    all_symptoms = []

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        extracted = extractor.extract(expanded)
        all_diagnoses.extend(extracted['diagnoses'])
        all_medications.extend(extracted['medications'])
        all_symptoms.extend(extracted['symptoms'])

    print(f"\nAcross all {len(df)} notes:")
    print(f"  Total diagnoses found:   {len(all_diagnoses)}")
    print(f"  Unique diagnoses:        {len(set(d.lower() for d in all_diagnoses))}")
    print(f"  Total medications found: {len(all_medications)}")
    print(f"  Unique medications:      {len(set(m.lower() for m in all_medications))}")
    print(f"  Total symptoms found:    {len(all_symptoms)}")
    print(f"  Unique symptoms:         {len(set(s.lower() for s in all_symptoms))}")

    print(f"\nTop diagnoses:")
    from collections import Counter
    for diag, count in Counter(d.lower() for d in all_diagnoses).most_common(5):
        print(f"    {diag:<30} mentioned {count} time(s)")

    print(f"\nTop medications:")
    for med, count in Counter(m.lower() for m in all_medications).most_common(5):
        print(f"    {med:<30} mentioned {count} time(s)")
