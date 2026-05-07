# src/preprocessing/dataset.py
# =============================================
# Synthetic Clinical Notes Dataset
# In production, this comes from your EHR system.
# =============================================

import pandas as pd


def load_clinical_notes() -> pd.DataFrame:
    """Load synthetic clinical notes dataset.

    Returns a DataFrame with columns:
      - note_id: unique identifier
      - patient_id: patient identifier
      - note_type: Progress Note, Discharge Summary, ED Note
      - department: Cardiology, Psychiatry, Emergency, etc.
      - text: the raw clinical note text
    """
    clinical_notes = [
        {
            "note_id": "N001",
            "patient_id": "P1001",
            "note_type": "Progress Note",
            "department": "Cardiology",
            "text": """Pt is a 67 y/o male presenting with chest pain radiating to left arm x 2 days.
            Hx of HTN, DM2, and hyperlipidemia. Current meds include metoprolol 50mg BID,
            lisinopril 20mg daily, metformin 1000mg BID. Vitals: BP 158/92, HR 88, T 98.6F.
            ECG shows ST depression in leads V4-V6. Troponin pending.
            Plan: Rule out MI. Admit to telemetry. Cardiology consult in AM.
            Start heparin drip per protocol. NPO after midnight for possible cath."""
        },
        {
            "note_id": "N002",
            "patient_id": "P1002",
            "note_type": "Discharge Summary",
            "department": "Psychiatry",
            "text": """Patient is a 34 y/o female admitted for SI with plan. Pt reported feeling
            hopeless and worthless for the past 3 months following job loss. Denied auditory
            or visual hallucinations. Hx of MDD, GAD. Started on sertraline 50mg daily.
            Participated in group therapy and individual CBT sessions during 5-day inpatient stay.
            Pt reports improved mood, denies current SI. Safety plan established.
            F/U with outpatient psychiatry in 1 week. Crisis hotline number provided.
            Discharge meds: sertraline 50mg daily, hydroxyzine 25mg PRN anxiety."""
        },
        {
            "note_id": "N003",
            "patient_id": "P1003",
            "note_type": "ED Note",
            "department": "Emergency",
            "text": """72 y/o female brought in by EMS after fall at home. Pt reports tripping over
            rug, hit head on coffee table. LOC x approximately 30 seconds per witness (husband).
            GCS 15 on arrival. Laceration to right forehead, approximately 3cm. CT head negative
            for acute bleed. C-spine cleared clinically. Wound irrigated and closed with 5 sutures.
            Pt lives with husband, has home health aide 3x/week. Hx of osteoporosis, Alzheimer's
            disease (mild). Current meds: donepezil 10mg daily, calcium + vit D, alendronate weekly.
            Discharge home with head injury precautions. F/U PCP in 2 days."""
        },
        {
            "note_id": "N004",
            "patient_id": "P1004",
            "note_type": "Progress Note",
            "department": "Oncology",
            "text": """55 y/o male with stage IIIA NSCLC dx 3 months ago, here for cycle 2 of
            carboplatin/pemetrexed. Pt tolerating chemo reasonably well. Reports mild nausea
            managed with ondansetron. Fatigue is moderate, limiting daily activities. No fevers,
            chills, or SOB. Weight stable at 78kg. Labs: WBC 3.8, Hgb 11.2, Plt 145, Cr 0.9.
            ANC 1.9 — adequate for treatment. Plan: proceed with cycle 2 today.
            Continue supportive meds. Recheck labs in 1 week. Discuss radiation planning
            at next visit. Pt asks about prognosis — discussed realistic expectations with
            emphasis on treatment goals. Pt understanding and wishes to continue."""
        },
        {
            "note_id": "N005",
            "patient_id": "P1005",
            "note_type": "Progress Note",
            "department": "Primary Care",
            "text": """42 y/o female here for annual wellness visit. No acute complaints.
            Hx of obesity (BMI 34.2), prediabetes (A1c 6.1 last visit), mild depression
            managed with exercise. Pt reports walking 30 min 4x/week. Diet improved —
            cooking at home more. Mood is better, sleeping well. Vitals: BP 128/82, HR 72.
            Labs ordered: CBC, CMP, A1c, lipid panel, TSH. Due for mammogram and colonoscopy
            referral (age 42, family hx colon ca in father at 58). Discussed weight management
            options including GLP-1 agonists. Pt interested but wants to try lifestyle
            changes for 3 more months first. RTC in 3 months with lab results."""
        },
        {
            "note_id": "N006",
            "patient_id": "P1006",
            "note_type": "Discharge Summary",
            "department": "Pulmonology",
            "text": """COPD exacerbation in 71 y/o male, former smoker (45 pack-year hx).
            Presented with worsening dyspnea, productive cough with yellow-green sputum x 4 days.
            SpO2 88% on RA at presentation. ABG: pH 7.32, pCO2 52, pO2 58. CXR showed
            hyperinflation, no consolidation. Started on BiPAP, IV methylprednisolone,
            azithromycin, and albuterol/ipratropium nebs q4h. Improved over 4 days.
            Discharge on prednisone taper, azithromycin to complete 5 day course,
            tiotropium 18mcg daily (new), albuterol PRN. Home O2 at 2L NC arranged.
            Pulmonary rehab referral placed. Smoking cessation counseling provided
            (pt quit 2 years ago). F/U pulmonology in 2 weeks."""
        },
        {
            "note_id": "N007",
            "patient_id": "P1007",
            "note_type": "Progress Note",
            "department": "Pediatrics",
            "text": """8 y/o male brought in by mother for persistent cough x 2 weeks. Cough is
            worse at night and with exercise. No fever, no sick contacts at school. Hx of eczema
            as an infant. Family hx: mother has asthma, older sister has allergic rhinitis.
            Exam: diffuse expiratory wheezing bilaterally, no retractions, SpO2 97%.
            Assessment: likely new diagnosis of asthma given atopic history and clinical
            presentation. Plan: start albuterol MDI 2 puffs PRN with spacer. If using rescue
            inhaler > 2x/week, will start low-dose ICS. Asthma action plan provided to mother.
            Demonstrated proper inhaler technique. RTC in 4 weeks or sooner if worsening."""
        },
        {
            "note_id": "N008",
            "patient_id": "P1008",
            "note_type": "ED Note",
            "department": "Emergency",
            "text": """29 y/o male presenting with severe epigastric pain radiating to back x 6 hours.
            Pain is 9/10, constant, worse after eating. Nausea with 2 episodes of vomiting.
            Social hx: drinks 6-8 beers daily for past 5 years. Denies drug use. Vitals: BP 142/88,
            HR 110, T 100.4F. Labs: lipase 1842 (ref <60), WBC 14.2, AST 68, ALT 45.
            CT abdomen: peripancreatic fat stranding consistent with acute pancreatitis,
            no necrosis. Assessment: acute alcoholic pancreatitis. Plan: NPO, aggressive
            IVF resuscitation with LR, IV morphine for pain, anti-emetics. Admit to medicine.
            GI consult if worsening. Addiction medicine consult for alcohol use disorder.
            Pt expressed interest in treatment program after stabilization."""
        },
        {
            "note_id": "N009",
            "patient_id": "P1009",
            "note_type": "Progress Note",
            "department": "Endocrinology",
            "text": """48 y/o female with poorly controlled T2DM (A1c 9.8, up from 8.2 six months ago).
            Current regimen: metformin 1000mg BID, glipizide 10mg BID. Pt admits to medication
            non-adherence — skipping doses when she feels fine. Also reports increased stress
            at work, eating more fast food, stopped exercising. BMI 38.1 (up from 36.5).
            Fasting glucose today: 218. Microalbumin/Cr ratio: 45 (elevated).
            Assessment: uncontrolled DM2 with early nephropathy. Plan: add semaglutide 0.25mg
            weekly (titrate to 1mg), continue metformin, discontinue glipizide (hypoglycemia risk
            with semaglutide). Referral to diabetes educator and nutritionist.
            Discussed risks of uncontrolled diabetes — neuropathy, blindness, amputation, kidney
            failure. Pt tearful but motivated. SMART goals set. F/U in 6 weeks with A1c."""
        },
        {
            "note_id": "N010",
            "patient_id": "P1010",
            "note_type": "Discharge Summary",
            "department": "Orthopedics",
            "text": """62 y/o female s/p right total knee arthroplasty for severe OA. Surgical course
            uncomplicated. Post-op day 1: PT evaluation — pt able to ambulate 50 feet with walker,
            flex knee to 75 degrees. Pain managed with multimodal approach — scheduled acetaminophen
            1000mg q6h, celecoxib 200mg BID, oxycodone 5mg q4h PRN (used 3 doses in 24h).
            Post-op day 2: improved to 100 feet ambulation, knee flexion 85 degrees, wound clean
            and dry. Discharge criteria met. Home with: acetaminophen, celecoxib, oxycodone 5mg
            #20 (discussed opioid risks and disposal), enoxaparin 40mg SQ daily x 14 days for DVT
            prophylaxis. Home PT arranged 3x/week. F/U ortho in 2 weeks for staple removal.
            Call if: fever >101.5, increasing redness/drainage, calf pain/swelling."""
        },
    ]

    df = pd.DataFrame(clinical_notes)
    return df


if __name__ == "__main__":
    df = load_clinical_notes()
    print(f"Dataset created: {len(df)} clinical notes")
    print(f"Departments: {list(df['department'].unique())}")
    print(f"Note types: {list(df['note_type'].unique())}")
    print(f"\nSample note preview (first 200 chars):")
    print(df.iloc[0]['text'][:200] + "...")