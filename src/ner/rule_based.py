import re
from typing import List, Dict

# Medical Dictionaries - obtained from medical ontologies like ICD10, Snowmed 10

KNOWN_DRUGS = {
    'metoprolol', 'lisinopril', 'metformin', 'heparin', 'sertraline',
    'hydroxyzine', 'donepezil', 'alendronate', 'carboplatin', 'pemetrexed',
    'ondansetron', 'prednisone', 'azithromycin', 'tiotropium', 'albuterol',
    'ipratropium', 'glipizide', 'semaglutide', 'acetaminophen', 'celecoxib',
    'oxycodone', 'enoxaparin', 'morphine', 'methylprednisolone',
    'calcium', 'aspirin', 'warfarin', 'atorvastatin', 'omeprazole',
    'amoxicillin', 'ibuprofen', 'insulin', 'levothyroxine'
}

KNOWN_DISEASES = {
    'hypertension', 'diabetes', 'hyperlipidemia', 'asthma', 'copd',
    'pneumonia', 'heart failure', 'coronary artery disease', 'stroke',
    'pancreatitis', 'osteoporosis', 'osteoarthritis', 'alzheimer',
    'depression', 'anxiety', 'obesity', 'prediabetes', 'nephropathy',
    'eczema', 'rhinitis', 'sepsis', 'anemia'
}

KNOWN_SYMPTOMS = {
    'chest pain', 'shortness of breath', 'nausea', 'vomiting', 'fatigue',
    'cough', 'fever', 'headache', 'dizziness', 'dyspnea', 'wheezing',
    'pain', 'swelling', 'bleeding', 'weakness', 'confusion',
    'hopeless', 'worthless', 'suicidal ideation'
}

KNOWN_PROCEDURES = {
    'ecg', 'electrocardiogram', 'ct', 'computed tomography', 'x-ray',
    'mri', 'ultrasound', 'biopsy', 'endoscopy', 'colonoscopy',
    'mammogram', 'catheterization', 'intubation', 'sutures',
    'arthroplasty', 'bipap'
}


def extract_entities_rule_based(text: str) -> List[Dict]:
    """
    Strategy:
      1. Dictionary lookup — match known terms against text
      2. Regex patterns — catch structured patterns like dosages and vitals
      3. Combine and deduplicate

    Args:
        text: clinical note text (use the EXPANDED version
              so abbreviations are already resolved)

    Returns:
        List of dicts, each with:
          - entity: the matched text
          - label: entity type (DRUG, DISEASE, SYMPTOM, etc.)
          - start: character position where entity starts
          - end: character position where entity ends
          - method: "dictionary" or "regex"
    """
    text_lower = text.lower()
    entities = []

    for drug in KNOWN_DRUGS:
        for match in re.finditer(r'\b' + re.escape(drug) + r'\b', text_lower):
            entities.append(
                {
                    'entity': text[match.start(): match.end()],
                    'label': 'DRUG',
                    'start': match.start(),
                    'end': match.end(),
                    'method': 'dictionary'
                                                    
                }
            )

    for disease in KNOWN_DISEASES:
        for match in re.finditer(r'\b' + re.escape(disease) + r'\b', text_lower):
            entities.append(
                {
                    'entity': text[match.start(): match.end()],
                    'label': 'DISEASE',
                    'start': match.start(),
                    'end': match.end(),
                    'method': 'dictionary'
                }
            )

    for symptom in KNOWN_SYMPTOMS:
        for match in re.finditer(r'\b' + re.escape(symptom) + r'\b', text_lower):
            entities.append({
                'entity': text[match.start():match.end()],
                'label': 'SYMPTOM',
                'start': match.start(),
                'end': match.end(),
                'method': 'dictionary',
            })

    for procedure in KNOWN_PROCEDURES:
        for match in re.finditer(r'\b' + re.escape(procedure) + r'\b', text_lower):
            entities.append({
                'entity': text[match.start():match.end()],
                'label': 'PROCEDURE',
                'start': match.start(),
                'end': match.end(),
                'method': 'dictionary',
            })

    
    # USING REGULAR EXPRESSIONS
    # Matches patterns that dictionaries cannot.
    # First - Dosage

    dosage_pattern = r'(\b\w+\b)\s+(\d+\.?\d*)\s*(mg|mcg|ml|units|g)\b'
    for match in re.finditer(dosage_pattern, text_lower):
        drug_name = match.group(1)
        if drug_name in KNOWN_DRUGS:
            entities.append({
                'entity': text[match.start(): match.end()],
                'label': 'DRUG_DOSAGE',
                'start': match.start(),
                'end': match.end(),
                'method': 'regex'
            })

    
    # Second - Vitals
    vitals_patterns = {
        'VITAL_BP': r'\b(?:blood pressure|bp)\s*:?\s*\d{2,3}/\d{2,3}',
        'VITAL_HR': r'\b(?:heart rate|hr|pulse)\s*:?\s*\d{2,3}\b',
        'VITAL_TEMP': r'\b(?:temp|temperature|t)\s*:?\s*\d{2,3}\.?\d*\s*[fc]?\b',
        'VITAL_O2': r'\b(?:oxygen saturation|spo2|o2 sat)\s*:?\s*\d{2,3}\s*%?',
    }

    for label, pattern in vitals_patterns.items():
        for match in re.finditer(pattern, text_lower):
            entities.append({
                'entity': text[match.start(): match.end()],
                'label': label,
                'start': match.start(),
                'end': match.end(),
                'method': 'regex'
            })

    # Lab values: "WBC 3.8", "Hemoglobin 11.2", "Creatinine 0.9"
    lab_pattern = r'\b(white blood cell count|hemoglobin|platelet count|creatinine|absolute neutrophil count|lipase|glucose)\s*:?\s*(\d+\.?\d*)'
    for match in re.finditer(lab_pattern, text_lower):
        entities.append({
            'entity': text[match.start():match.end()],
            'label': 'LAB_VALUE',
            'start': match.start(),
            'end': match.end(),
            'method': 'regex',
        })

    # Age pattern: "67 year old" or "67 y/o"
    age_pattern = r'\b(\d{1,3})\s*(?:year old|y/o)\b'
    for match in re.finditer(age_pattern, text_lower):
        entities.append({
            'entity': text[match.start():match.end()],
            'label': 'AGE',
            'start': match.start(),
            'end': match.end(),
            'method': 'regex',
        })

    
    # ── DEDUPLICATE ──
    # Same entity might be caught by both dictionary and regex.
    # Keep the one with the more specific label.
    entities = _deduplicate_entities(entities)

    # Sort by position in text
    entities.sort(key = lambda e: e['start'])

    return entities


def _deduplicate_entities(entities: List[Dict]) -> List[Dict]:
    """Remove duplicate/overlapping entities.

    When two entities overlap, keep the longer one (more specific).
    When same span is tagged by both dictionary and regex, keep regex
    (it usually has a more specific label like DRUG_DOSAGE vs DRUG).
    """
    if not entities:
        return entities
    
    # Sort by start positon and by length (longer first)
    entities.sort(key=lambda e: (e['start'], -(e['end']- e['start'])))

    deduplicated = [entities[0]]
    for entity in entities[1:]:
        prev = deduplicated[-1]

        # It there is an overlap:
        if entity['start'] < prev['end']:
            
            # Keep the longer one
            if (entity['end'] - entity['start']) > (prev['end']- prev['start']):
                deduplicated[-1] = entity

            # Keep regex (higher priority and more specific) if length is the same
            elif entity['method'] == 'regex'and prev['method'] == 'dictionary':
                deduplicated[-1] = entity

        else: 
            deduplicated.append(entity)

    return deduplicated

def display_entities(text: str, entities: List[Dict]) -> None:
    """Pretty-print extracted entities grouped by type.

    This is a utility function for debugging and demonstration.
    In production, you'd write entities to a database or API.
    """
    print(f"Found {len(entities)} entities:\n")

    #Group by label
    by_label = {}
    for e in entities:
        label = e['label']
        if label not in by_label:
            by_label[label] = []
        by_label[label].append(e)

    for label, ents in sorted(by_label.items()):
        print(f" {label}:")
        for e in ents:
            print(f"    → \"{e['entity']}\"  (pos {e['start']}–{e['end']}, {e['method']})")
    print()






