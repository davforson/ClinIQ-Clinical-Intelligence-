import re
from typing import List, Dict, Tuple

# URGENCY KEYWORD PATTERNS
CRITICAL_PATTERNS = [
    # Life-threatening conditions
    r'\b(?:cardiac arrest|code blue|pulseless|asystole)\b',
    r'\b(?:active bleeding|hemorrhaging|massive transfusion)\b',
    r'\b(?:respiratory failure|intubat|ventilat)\b',
    r'\b(?:septic shock|anaphylaxis|anaphylactic)\b',
    r'\b(?:stroke|cerebrovascular accident|tpa)\b',
    r'\b(?:acute myocardial infarction|stemi|nstemi)\b',
    r'\b(?:hemodynamically unstable|crashing|deteriorat)\b',

    # Mental health emergencies
    r'\b(?:suicidal ideation|suicidal|suicide|self[- ]harm)\b',
    r'\b(?:homicidal ideation|homicidal|threat.{0,15}harm)\b',
    r'\b(?:overdose|ingestion.{0,20}intent)\b',
    r'\b(?:psychotic|psychosis|delusion|hallucination)\b',

    # Acute danger
    r'\b(?:unstable vital|critical lab|emergent|life[- ]threatening)\b',
]

URGENT_PATTERNS = [
    # Acute conditions requiring prompt attention
    r'\b(?:acute pancreatitis|acute kidney|acute renal)\b',
    r'\b(?:pulmonary embolism|deep vein thrombosis)\b',
    r'\b(?:new onset|newly diagnosed|new diagnosis)\b',
    r'\b(?:uncontrolled|poorly controlled|non[- ]?adherence)\b',
    r'\b(?:worsening|deteriorat|declin|exacerbation)\b',
    r'\b(?:admission|admit|admitted|hospitalize)\b',
    r'\b(?:fever|tachycardia|tachycardic|hypotensive)\b',
    r'\b(?:fall|fell|trauma|laceration|fracture)\b',

    # Substance abuse concerns
    r'\b(?:alcohol use disorder|substance abuse|addiction)\b',
    r'\b(?:withdrawal|detox|intoxicat)\b',

    # Abnormal results
    r'\b(?:abnormal|elevated|critically low|critically high)\b',
    r'\b(?:positive troponin|lipase.*(?:elevated|high|\d{3,}))\b',
]

ROUTINE_INDICATORS = [
    # Signs of stability
    r'\b(?:annual wellness|well[- ]?visit|routine check|follow[- ]?up)\b',
    r'\b(?:stable|unchanged|unremarkable|within normal)\b',
    r'\b(?:improved|improving|better|resolved)\b',
    r'\b(?:no acute|no complaint|denies|negative for)\b',
    r'\b(?:preventive|screening|vaccination|immunization)\b',
    r'\b(?:refill|maintenance|chronic stable)\b',
]

def classify_urgency(text: str, ) -> Dict: 
    """Classify a clinical note's urgency level.

    Scans for keyword patterns in three tiers:
      CRITICAL → immediate life threat or safety concern
      URGENT   → acute condition needing prompt attention
      ROUTINE  → stable, preventive, or follow-up care

    Priority: CRITICAL > URGENT > ROUTINE
    If no patterns match, defaults to ROUTINE with low confidence.

    Args:
        text: clinical note text (expanded version preferred)

    Returns:
        Dict with:
          - level: "CRITICAL", "URGENT", or "ROUTINE"
          - confidence: 0.0–1.0 (based on number of matching patterns)
          - triggers: list of patterns that matched
          - all_matches: dict of matches per level
    """
    text_lower = text.lower()

    # Count matches at each level
    critical_matches = _find_matches(text_lower, CRITICAL_PATTERNS)
    urgent_matches = _find_matches(text_lower, URGENT_PATTERNS)
    routine_matches = _find_matches(text_lower, ROUTINE_INDICATORS)

    all_matches = {
        'critical': critical_matches,
        'urgent': urgent_matches,
        'routine': routine_matches
    }

    # Determine level based on what matched
    if critical_matches:
        level = 'CRITICAL'
        # Confidence scales with the number of triggers matched
        confidence = min(0.6 + len(critical_matches)*0.1, 0.99)
        triggers = critical_matches
    elif urgent_matches:
        level = 'URGENT'
        confidence = min(0.5 + len(urgent_matches)*0.1, 0.95)
        triggers = urgent_matches
    elif routine_matches:
        level = 'ROUTINE'
        confidence = min(0.5 + len(urgent_matches)*0.1, 0.95)
        triggers = routine_matches
    else:
        level = 'ROUTINE'
        confidence = 0.3
        triggers = []


    return {
        'level': level,
        'confidence': round(confidence, 2),
        'triggers': triggers,
        'all_matches': all_matches
    }

def _find_matches(text: str, patterns: List[str]) -> List[str]:
    """Find all pattern matches in text.

    Returns the actual matched text, not the pattern.
    This makes the output human-readable for clinician review.

    re.findall can return tuples when patterns contain groups,
    so we flatten everything to strings.
    """
    matches = []
    for pattern in patterns:
        found = re.findall(pattern, text)
        for item in found:
            if isinstance(item, tuple):
                matches.append(next(s for s in item if s))
            else: 
                matches.append(item)
    return matches

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    print("=" * 70)
    print("RULE-BASED URGENCY CLASSIFICATION")
    print("=" * 70)

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        result = classify_urgency(expanded)

        # Color-code the level for visual scanning
        level = result['level']
        indicator = {"CRITICAL": "🔴", "URGENT": "🟡", "ROUTINE": "🟢"}[level]

        print(f"\n  {indicator} {row['note_id']} | {row['department']:<15} → {level} "
              f"(conf: {result['confidence']:.0%})")

        if result['triggers']:
            triggers_display = ", ".join(result['triggers'][:5])
            print(f"     Triggers: {triggers_display}")


