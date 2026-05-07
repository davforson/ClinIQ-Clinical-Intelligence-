# ClinIQ — Clinical Intelligence from Unstructured Notes

**An end-to-end NLP & LLM pipeline that transforms raw clinical notes into structured, searchable, actionable healthcare insights.**

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B.svg)](https://streamlit.io)
[![Hugging Face](https://img.shields.io/badge/HuggingFace-Transformers-yellow.svg)](https://huggingface.co)

---

## The Problem

Hospitals generate **millions of clinical notes** — free-text written by doctors, nurses, and specialists. These notes contain critical patient information buried in unstructured text full of medical abbreviations, jargon, and shorthand:

```
"Pt is a 67 y/o male presenting with chest pain radiating to left arm.
 Hx of HTN, DM2. Started on metoprolol 50mg BID. Plan: rule out MI."
```

This data is **unsearchable, unanalyzable, and invisible** to traditional tools like SQL or Excel. Diagnoses get missed in billing. Mental health flags go undetected. Clinical trends remain hidden across departments.

## The Solution

**ClinIQ** processes raw clinical notes through a full NLP/LLM pipeline and surfaces structured insights through an interactive dashboard:

- **Named Entity Recognition** — automatically extracts diseases, drugs, symptoms, procedures, vitals, and lab values
- **Urgency Classification** — triages notes as Critical, Urgent, or Routine using rule-based, ML, and zero-shot approaches
- **Topic Discovery** — uncovers hidden clinical themes across thousands of notes without supervision
- **Clinical Summarization** — generates nursing handoff, billing, and patient-friendly summaries
- **Question Answering** — answers natural language questions grounded in actual patient records
- **Structured Data Extraction** — converts free-text into JSON for billing systems and quality dashboards
- **Semantic Search & RAG** — finds clinically similar notes by meaning, not just keywords
- **Production Dashboard** — Streamlit app with urgency triage, entity exploration, and semantic search

---

## Architecture

```
                            ┌──────────────────────┐
                            │   Raw Clinical Notes  │
                            │   (Unstructured Text) │
                            └──────────┬───────────┘
                                       │
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                   ▼
            ┌──────────────┐  ┌──────────────┐  ┌─────────────────┐
            │ Preprocessing │  │   Abbrev.    │  │   Tokenization  │
            │   Pipeline    │  │  Expansion   │  │  & Lemmatization │
            └──────┬───────┘  └──────────────┘  └─────────────────┘
                   │
     ┌─────────────┼─────────────┬──────────────┐
     ▼             ▼             ▼              ▼
┌─────────┐ ┌───────────┐ ┌──────────┐  ┌────────────┐
│   NER   │ │ Classify  │ │  Topics  │  │ Embeddings │
│ 3 models│ │ 3 methods │ │ LDA+NMF  │  │ + ChromaDB │
└────┬────┘ └─────┬─────┘ └────┬─────┘  └─────┬──────┘
     │            │            │               │
     ▼            ▼            ▼               ▼
┌─────────┐ ┌───────────┐ ┌──────────┐  ┌────────────┐
│Entities │ │  Urgency  │ │  Hidden  │  │    RAG     │
│  Table  │ │  Triage   │ │  Themes  │  │  Pipeline  │
└────┬────┘ └─────┬─────┘ └────┬─────┘  └─────┬──────┘
     │            │            │               │
     └────────────┴────────────┴───────────────┘
                          │
                ┌─────────▼──────────┐
                │  Streamlit Dashboard│
                │  (Production App)   │
                └────────────────────┘
```

---

## Key Features

### Multi-Approach NER (3 models merged)
| Approach | What It Catches | Speed |
|----------|----------------|-------|
| Rule-based (regex + dictionaries) | Dosages, vitals, lab values | ~1ms/note |
| spaCy (statistical) | Dates, numbers, physician names | ~5ms/note |
| Biomedical Transformer (d4data/biomedical-ner-all) | Diseases, drugs, symptoms, procedures | ~500ms/note |

All three are merged with **priority-based conflict resolution**: Transformer > Rules > spaCy.

### Ensemble Classification (3 methods + majority voting)
| Method | Training Data Needed | Accuracy |
|--------|---------------------|----------|
| Rule-based (keyword patterns) | None | High for known patterns |
| TF-IDF + Logistic Regression | 30+ labeled examples | Moderate |
| Zero-shot (BART-large-mnli) | None | High across all categories |

Safety override: if rule-based flags **CRITICAL** (e.g., suicidal ideation), the final label is always CRITICAL regardless of other models.

### RAG Pipeline (built two ways)
- **From scratch** — SentenceTransformers + ChromaDB + extractive QA
- **LangChain** — HuggingFaceEmbeddings + Chroma + PromptTemplate

Both support **metadata-filtered search** (e.g., "find similar notes in Emergency only").

---

## Tech Stack

| Category | Tools |
|----------|-------|
| Language | Python 3.10+ |
| NLP | NLTK, spaCy, scikit-learn |
| LLM/Transformers | Hugging Face Transformers, sentence-transformers |
| Vector Database | ChromaDB |
| RAG Framework | LangChain |
| Dashboard | Streamlit, Plotly |
| ML | scikit-learn (TF-IDF, LDA, NMF, Logistic Regression) |

All models run **locally** — no API keys, no data sent externally. HIPAA-friendly by design.

---

## Project Structure

```
ClinIQ/
├── src/
│   ├── preprocessing/
│   │   ├── dataset.py              # Synthetic clinical notes (10 notes, 9 departments)
│   │   ├── abbreviations.py        # Medical abbreviation expander (60+ abbreviations)
│   │   └── pipeline.py             # Multi-version text preprocessing
│   ├── ner/
│   │   ├── rule_based.py           # Regex + medical dictionary NER
│   │   ├── spacy_ner.py            # spaCy general-purpose NER
│   │   ├── transformer_ner.py      # Biomedical transformer NER
│   │   └── combined_ner.py         # Merged engine with conflict resolution
│   ├── classification/
│   │   ├── urgency_rules.py        # Rule-based urgency triage
│   │   ├── tfidf_classifier.py     # TF-IDF + Logistic Regression
│   │   ├── zero_shot.py            # Zero-shot transformer classifier
│   │   └── combined_classifier.py  # Majority voting ensemble
│   ├── topic_modeling/
│   │   ├── lda_model.py            # Latent Dirichlet Allocation
│   │   └── nmf_model.py            # Non-negative Matrix Factorization
│   ├── llm/
│   │   ├── summarizer.py           # Multi-format clinical summarization
│   │   ├── qa_engine.py            # Extractive question answering
│   │   └── structured_extractor.py # Free-text → structured JSON extraction
│   ├── embeddings/
│   │   ├── embedding_engine.py     # Text → vector embeddings
│   │   ├── vector_store.py         # ChromaDB semantic search
│   │   ├── rag_pipeline.py         # RAG from scratch
│   │   └── langchain_rag.py        # RAG with LangChain
│   └── dashboard/
│       └── app.py                  # Streamlit production dashboard
├── data/
│   └── processed/
│       ├── extracted_entities.csv
│       └── classifications.csv
├── requirements.txt
├── .gitignore
└── README.md
```

---

## Quick Start

### 1. Clone and set up

```bash
git clone https://github.com/YOUR_USERNAME/ClinIQ.git
cd ClinIQ
python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
```

### 2. Run individual modules

```bash
# Preprocessing
python -m src.preprocessing.run_preprocessing

# Named Entity Recognition
python -m src.ner.combined_ner

# Classification
python -m src.classification.combined_classifier

# Topic Modeling
python -m src.topic_modeling.lda_model
python -m src.topic_modeling.nmf_model

# Summarization & QA
python -m src.llm.summarizer
python -m src.llm.qa_engine
python -m src.llm.structured_extractor

# RAG Pipeline
python -m src.embeddings.rag_pipeline

# LangChain RAG
python -m src.embeddings.langchain_rag
```

### 3. Launch the dashboard

```bash
streamlit run src/dashboard/app.py
```

Opens at `http://localhost:8501` with five interactive tabs: Overview, Entity Explorer, Urgency Triage, Note Viewer, and Semantic Search.

---

## Sample Results

### Structured Data Extraction
```json
{
  "demographics": {"age": 67, "gender": "male"},
  "diagnoses": ["Hypertension", "Diabetes", "hyperlipidemia"],
  "medications": ["metoprolol 50mg", "lisinopril 20mg", "metformin 1000mg", "heparin"],
  "symptoms": ["chest pain"],
  "procedures": ["Electrocardiogram"],
  "vitals": ["Blood pressure 158/92", "Heart rate 88"],
  "plan": "Rule out Myocardial infarction",
  "follow_up": "Cardiology consult in AM"
}
```

### Semantic Search
```
Query: "patient with diabetes and poor medication adherence"

  #1 [0.933] N009 | Endocrinology — A1c 9.8, skipping doses
  #2 [1.078] N005 | Primary Care  — prediabetes, A1c 6.1
  #3 [1.385] N001 | Cardiology    — history of DM2
```

### RAG Question Answering
```
Q: "What is the patient's A1c level?"
A: "9.8" (confidence: 92.3%, source: N009 Endocrinology)
```

---

## Models Used

| Model | Purpose | Size |
|-------|---------|------|
| `d4data/biomedical-ner-all` | Biomedical Named Entity Recognition | ~500MB |
| `facebook/bart-large-mnli` | Zero-shot text classification | ~1.6GB |
| `Falconsai/text_summarization` | Abstractive summarization | ~250MB |
| `deepset/roberta-base-squad2` | Extractive question answering | ~500MB |
| `all-MiniLM-L6-v2` | Text embeddings for semantic search | ~80MB |
| `en_core_web_sm` | spaCy general NER | ~12MB |

All models are downloaded from Hugging Face on first run and cached locally.

---

## Future Improvements

- [ ] Fine-tune a clinical classification model on labeled hospital data
- [ ] Add generative QA with Claude/GPT-4 API (with HIPAA-compliant hosting)
- [ ] Scale to 500K+ notes with distributed vector database (Pinecone/Weaviate)
- [ ] Add clinical note de-identification (PHI removal) for real data
- [ ] Deploy dashboard to Streamlit Cloud
- [ ] Add LlamaIndex as an alternative RAG framework
- [ ] Implement model monitoring and drift detection

---

## What This Demonstrates

This project covers the full spectrum of skills required for **Data Scientist / AI Engineer** roles working with unstructured data:

- **NLP**: tokenization, lemmatization, NER, text classification, topic modeling, TF-IDF
- **LLMs**: transformer models, zero-shot learning, summarization, question answering
- **Generative AI**: RAG architecture, prompt engineering, structured extraction
- **Vector Databases**: embeddings, semantic search, ChromaDB
- **Frameworks**: LangChain, Hugging Face, scikit-learn, spaCy
- **Production**: Streamlit dashboard, modular architecture, Git version control

---

## License

MIT License — see [LICENSE](LICENSE) for details.

---

*Built as an end-to-end learning project covering NLP, LLMs, and Generative AI for healthcare applications.*
