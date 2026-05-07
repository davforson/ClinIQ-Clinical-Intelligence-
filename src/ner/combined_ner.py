import pandas as pd
from typing import List, Dict

from src.ner.rule_based import extract_entities_rule_based
from src.ner.spacy_ner import extract_entities_spacy
from src.ner.transformer_ner import BiomedicalNER, display_transformer_entities

class ClinicalNER:
    """Combined clinical NER engine.

    Merges results from three approaches:
      1. Rule-based (regex + dictionaries)
      2. spaCy (general English NER)
      3. Transformer (biomedical NER)

    Conflict resolution priority:
      Transformer > Rule-based > spaCy

    Why this order? The transformer model is most accurate for
    medical entities. Rules catch structured patterns the transformer
    might miss. spaCy catches general entities but often mislabels
    medical terms (e.g., calling "Cardiology" an ORG).
    """
    def __init__(self):
        """Initialize all three NER components."""
        print("Initializing Combined Clinical NER Engine")
        print("-" * 45)
        self.bio_ner = BiomedicalNER()
        print("All NER components ready.\n")


    def extract_all_entities(self, text: str) -> Dict: 
        """Run all three NER approaches and return merged results.

        Args:
            text: clinical note text (expanded version)

        Returns:
            Dict with:
              - entities: merged list of all detected entities
              - by_method: entities grouped by detection method
              - by_label: entities grouped by entity type
              - summary: count per entity type
        """
        # Run all three
        rule_entities = extract_entities_rule_based(text)
        spacy_entities = extract_entities_spacy(text)
        transformer_entities = self.bio_ner.extract_entities(text)

        #Merge with conflict resolution
        merged = self._merge_entities(rule_entities, spacy_entities, transformer_entities)

        # Organize results
        by_method = {
            'rule_based': rule_entities,
            'spacy': spacy_entities,
            'transformer': transformer_entities
        }

        by_label = {}
        for e in merged:
            label = e['label']
            if label not in by_label:
                by_label[label] = []
            by_label[label].append(e)

        summary = {label: len(ents) for label, ents in by_label.items()}

        return {
            'entities': merged,
            'by_method': by_method,
            'by_label': by_label,
            'summary': summary,
        }
    

    def _merge_entities(self, 
                        rule_ents: List[Dict],
                        spacy_ents: List[Dict],
                        transformer_ents: List[Dict]) -> List[Dict]:
        """Merge entities from all three sources with conflict resolution.

        Priority: transformer > rule_based > spacy

        When two entities overlap in position, we keep the higher-priority one.
        Non-overlapping entities from all sources are kept.
        """
        # Assign priority scores
        for e in transformer_ents:
            e['priority'] = 3
        for e in rule_ents:
            e['priority'] = 2
        for e in spacy_ents:
            e['priority'] = 1

        # Combine all entities
        all_entities = transformer_ents + rule_ents + spacy_ents

        # Sort by start position, then by priority (highest first)
        all_entities.sort(key=lambda e: (e['start'], -e['priority']))

        # Resolve overlaps: keep higher priority
        if not all_entities:
            return []
        
        merged = [all_entities[0]]
        for entity in all_entities[1:]:
            prev = merged[-1]
            # Check for overlap
            if entity['start'] < prev['end']:
                # Overlapping — keep higher priority
                if entity['priority'] > prev['priority']:
                    merged[-1] = entity
            else:
                merged.append(entity)

        # Clean up: remove the priority key (internal use only)
        for e in merged:
            e.pop('priority', None)

        return merged
    
def process_all_notes(ner_engine: ClinicalNER, df: pd.DataFrame) -> pd.DataFrame:
    """Process all clinical notes through the combined NER engine.

    Returns a DataFrame with one row per entity found — this is
    the structured output your analysts and dashboards consume.

    This transforms unstructured text into a queryable table:
      note_id | entity        | label          | confidence
      N001    | metoprolol    | Medication     | 0.95
      N001    | hypertension  | Disease_disorder| 0.98
      N001    | chest pain    | Sign_symptom   | 0.92
    """
    from src.preprocessing.abbreviations import expand_abbreviations

    all_results = []

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        result = ner_engine.extract_all_entities(expanded)

        for entity in result['entities']:
            all_results.append({
                'note_id': row['note_id'],
                'patient_id': row['patient_id'],
                'department': row['department'],
                'note_type': row['note_type'],
                'entity': entity['entity'],
                'label': entity['label'],
                'confidence': entity.get('confidence', 1.0),
                'method': entity['method'],
            })

    return pd.DataFrame(all_results)

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes

    df = load_clinical_notes()

    # Initialize combined engine
    ner_engine = ClinicalNER()

    # Process all notes
    print("Processing all clinical notes...\n")
    entities_df = process_all_notes(ner_engine, df)

    # ── RESULTS ──
    print("=" * 70)
    print("ENTITY EXTRACTION RESULTS")
    print("=" * 70)
    print(f"\nTotal entities extracted: {len(entities_df)}")
    print(f"Unique entity types: {entities_df['label'].nunique()}")

    print(f"\nEntities per type:")
    for label, count in entities_df['label'].value_counts().items():
        print(f"  {label:<25} {count}")

    print(f"\nEntities per method:")
    for method, count in entities_df['method'].value_counts().items():
        print(f"  {method:<15} {count}")

    print(f"\nEntities per department:")
    for dept, count in entities_df.groupby('department').size().items():
        print(f"  {dept:<15} {count}")

    print(f"\nTop 10 most frequently mentioned entities:")
    top_entities = entities_df.groupby(['entity', 'label']).size().reset_index(name='count')
    top_entities = top_entities.sort_values('count', ascending=False).head(10)
    for _, row in top_entities.iterrows():
        print(f"  \"{row['entity']}\" [{row['label']}] — mentioned {row['count']} time(s)")

    # Save to CSV for downstream use
    entities_df.to_csv("data/processed/extracted_entities.csv", index=False)
    print(f"\nEntities saved to data/processed/extracted_entities.csv")
        

