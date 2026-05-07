import re

MEDICAL_ABBREVIATIONS = {
    # ── Patient & History ──
    r'\bPt\b': 'Patient',
    r'\bpt\b': 'patient',
    r'\bHx\b': 'History',
    r'\bFHx\b': 'Family history',
    r'\bHPI\b': 'History of present illness',

    # ── Diagnoses ──
    r'\bDx\b': 'Diagnosis',
    r'\bHTN\b': 'Hypertension',
    r'\bDM2\b': 'Type 2 Diabetes',
    r'\bDM\b': 'Diabetes Mellitus',
    r'\bCOPD\b': 'Chronic obstructive pulmonary disease',
    r'\bMI\b': 'Myocardial infarction',
    r'\bDVT\b': 'Deep vein thrombosis',
    r'\bMDD\b': 'Major depressive disorder',
    r'\bGAD\b': 'Generalized anxiety disorder',
    r'\bOA\b': 'Osteoarthritis',
    r'\bNSCLC\b': 'Non-small cell lung cancer',
    r'\bT2DM\b': 'Type 2 Diabetes Mellitus',

    # ── Symptoms ──
    r'\bSOB\b': 'Shortness of breath',
    r'\bc/o\b': 'complains of',
    r'\bLOC\b': 'Loss of consciousness',
    r'\bSI\b': 'Suicidal ideation',

    # ── Medications & Orders ──
    r'\bTx\b': 'Treatment',
    r'\bRx\b': 'Prescription',
    r'\bPRN\b': 'as needed',
    r'\bBID\b': 'twice daily',
    r'\bTID\b': 'three times daily',
    r'\bQID\b': 'four times daily',
    r'\bq4h\b': 'every 4 hours',
    r'\bq6h\b': 'every 6 hours',
    r'\bNPO\b': 'nothing by mouth',
    r'\bIVF\b': 'intravenous fluids',
    r'\bICS\b': 'inhaled corticosteroid',
    r'\bMDI\b': 'metered-dose inhaler',
    r'\bx\b': 'for',

    # ── Vitals & Labs ──
    r'\bBP\b': 'Blood pressure',
    r'\bHR\b': 'Heart rate',
    r'\bSpO2\b': 'Oxygen saturation',
    r'\bRA\b': 'room air',
    r'\bWBC\b': 'White blood cell count',
    r'\bHgb\b': 'Hemoglobin',
    r'\bPlt\b': 'Platelet count',
    r'\bCr\b': 'Creatinine',
    r'\bANC\b': 'Absolute neutrophil count',
    r'\bGCS\b': 'Glasgow Coma Scale',
    r'\bABG\b': 'Arterial blood gas',
    r'\bCXR\b': 'Chest X-ray',
    r'\bECG\b': 'Electrocardiogram',
    r'\bCT\b': 'Computed tomography',

    # ── Clinical Actions ──
    r'\bF/U\b': 'Follow up',
    r'\bRTC\b': 'Return to clinic',
    r'\bPCP\b': 'Primary care physician',
    r'\bPT\b': 'Physical therapy',
    r'\bCBT\b': 'Cognitive behavioral therapy',
    r'\bs/p\b': 'status post',
    r'\bEMS\b': 'Emergency medical services',
    r'\bGI\b': 'Gastrointestinal',

    # ── Units & Misc ──
    r'\by/o\b': 'year old',
    r'\bNC\b': 'nasal cannula',
    r'\bSQ\b': 'subcutaneous',
    r'\bLR\b': 'Lactated Ringers',
    r'\bBMI\b': 'Body mass index',
}

def expand_abbreviations(text: str) -> str:
    """Replace medical abbreviations with their full forms.

    Uses regex word boundaries (\b) to avoid partial matches.
    For example, \bPt\b matches "Pt" but NOT "Pts" or "apt".

    Args:
        text: raw clinical note text

    Returns:
        text with all recognized abbreviations replaced
    """

    expanded = text
    for pattern, replacement in MEDICAL_ABBREVIATIONS.items():
        expanded = re.sub(pattern, replacement, expanded)
    return expanded


if __name__ == "__main__":
    # Test with 2 clinical sentences
    test1 = "Pt is a 67 y/o male with HTN and DM2. Vitals: BP 158/92, HR 88. Plan: rule out MI."
    test2 = "Pt c/o SOB x 3 days. Hx of COPD. SpO2 88% on RA. Started on BiPAP. F/U pulmonology."

    print("TEST 1")
    print("ORIGINAL: ", test1)
    print("EXPANDED: ", expand_abbreviations(test1))

    print("\nTEST 2")
    print("ORIGINAL: ", test2)
    print("EXPANDED: ", expand_abbreviations(test2))