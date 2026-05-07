import textwrap
from typing import Dict, List, Optional
from src.embeddings.vector_store import ClinicalVectorStore
from src.llm.qa_engine import ClinicalQA

class ClinicalRAG:
    """Retrieval-Augmented Generation for clinical notes.

    Architecture:
      Question → [Retriever] → relevant notes → [Generator] → answer

    The Retriever is the vector store (semantic search).
    The Generator is the QA model (extractive answers).

    For production with generative answers, you'd replace
    the QA model with an LLM (GPT-4, Claude, Llama) that
    can synthesize information across multiple notes.
    We use extractive QA here because:
      1. It runs locally (no API keys)
      2. It doesn't hallucinate (only extracts from given text)
      3. It demonstrates the RAG architecture clearly
    """
    def __init__(self):
        """Initialize retriever and generator components."""
        print("=" * 50)
        print("Initializing Clinical RAG Pipeline")
        print("=" * 50)
        self.vector_store = ClinicalVectorStore()
        self.qa_engine = ClinicalQA()
        print("\nRAG Pipeline ready.\n")

    def load_notes(self, notes: List[Dict]) -> None:
        """Load clinical notes into the vector store.

        Call this once to index all notes. After this,
        the system can answer questions about any of them.
        """
        self.vector_store.add_notes(notes)

    def query(self, question: str, top_k: int = 3,
               department_filter: Optional[str] = None) -> Dict:
        """Ask a question and get an answer grounded in clinical notes.

        This is the main RAG loop:
          1. RETRIEVE: find relevant notes via semantic search
          2. EXTRACT: use QA to find the answer in each note
          3. SYNTHESIZE: combine answers with source attribution

        Args:
            question: natural language question
            top_k: how many notes to retrieve
            department_filter: optional department filter

        Returns:
            Dict with:
              - question: the original question
              - answer: best answer found
              - sources: list of source notes with relevance scores
              - all_answers: answers from each retrieved note
        """
        # ── Step 1: RETRIEVE ──
        retrieved_notes = self.vector_store.search(
            query=question,
            top_k=top_k,
            department_filter=department_filter,
        )

        if not retrieved_notes:
            return {
                'question': question,
                'answer': "No relevant notes found.",
                'sources': [],
                'all_answers': [],
            }
        
        # ── Step 2: EXTRACT answers from each retrieved note ──
        all_answers = []
        for note in retrieved_notes:
            qa_result = self.qa_engine.ask(
                question=question,
                context=note['text'],
            )

            all_answers.append({
                'note_id': note['note_id'],
                'department': note['metadata'].get('department', 'Unknown'),
                'answer': qa_result['answer'],
                'confidence': qa_result['confidence'],
                'answerable': qa_result['answerable'],
                'relevance_distance': note.get('distance', None),
            })

        # ── Step 3: SYNTHESIZE — pick the best answer ──
        # Sort by QA confidence (highest first)
        answerable = [a for a in all_answers if a['answerable']]
        if answerable:
            best = max(answerable, key=lambda a: a['confidence'])
            answer = best['answer']
            source_note = best['note_id']
        else:
            answer = "Could not find a confident answer in the retrieved notes."
            source_note = None

        return {
            'question': question,
            'answer': answer,
            'source_note': source_note,
            'sources': retrieved_notes,
            'all_answers': all_answers,
        }
    
def display_rag_result(result: Dict) -> None:
    """Pretty-print a RAG query result."""
    print(f"\n  Q: {result['question']}")

    if result['source_note']:
        print(f"  A: {result['answer']}")
        print(f"     Source: {result['source_note']}")
    else:
        print(f"  A: {result['answer']}")

    print(f"\n  Retrieved notes:")
    for ans in result['all_answers']:
        status = "✅" if ans['answerable'] else "──"
        print(f"    {status} {ans['note_id']} ({ans['department']:<14}) "
              f"→ \"{ans['answer'][:60]}\" "
              f"(conf: {ans['confidence']:.1%})")
        

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize RAG pipeline
    rag = ClinicalRAG()

    # Load all notes into the vector store
    notes = []
    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        notes.append({
            'note_id': row['note_id'],
            'text': expanded,
            'metadata': {
                'department': row['department'],
                'note_type': row['note_type'],
                'patient_id': row['patient_id'],
            },
        })

    rag.load_notes(notes)

    # ── RAG Queries ──
    print("=" * 70)
    print("RAG — QUESTION ANSWERING OVER ALL CLINICAL NOTES")
    print("=" * 70)

    questions = [
        "Which patients have diabetes and what are their A1c levels?",
        "Are there any patients with suicidal ideation?",
        "What medications are prescribed for pain management?",
        "Which patients were admitted to the hospital?",
        "Are there any patients with substance abuse concerns?",
        "What cancer treatments are being administered?",
        "Which patients have breathing or respiratory problems?",
    ]

    for question in questions:
        result = rag.query(question, top_k=3)
        display_rag_result(result)
        print(f"\n  {'─' * 60}")

    # ── Filtered search demo ──
    print(f"\n{'=' * 70}")
    print("FILTERED RAG — Search Within a Department")
    print("=" * 70)

    result = rag.query(
        "What is the treatment plan?",
        top_k=2,
        department_filter="Emergency",
    )
    print(f"\n  [Filter: Emergency Department only]")
    display_rag_result(result)
        
