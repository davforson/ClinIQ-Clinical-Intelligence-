import chromadb
from typing import List, Dict, Optional
from src.embeddings.embedding_engine import ClinicalEmbeddingEngine

class ClinicalVectorStore:
    """Vector database for clinical note embeddings.

    Stores:
      - The embedding vector (for similarity search)
      - The original text (returned with search results)
      - Metadata (note_id, department, note_type, patient_id)

    Metadata enables FILTERED search:
      "Find notes similar to 'chest pain' but ONLY in Cardiology"
    """
    def __init__(self, collection_name: str = "clinical_notes"):
        """Initialize ChromaDB and the embedding engine.

        ChromaDB creates a local database in memory by default.
        For persistent storage: chromadb.PersistentClient(path="./chroma_db")

        Args:
            collection_name: name for this collection of embeddings
        """
        print("Initializing Vector Store...")
        self.embedding_engine = ClinicalEmbeddingEngine()

        # In-memory client for development.
        # For production: chromadb.PersistentClient(path="./data/chroma_db")
        self.client = chromadb.Client()

        # Delete collection if it already exists (clean start for dev)
        try:
            self.client.delete_collection(collection_name)
        except Exception:
            pass

        self.collection = self.client.create_collection(
            collection_name,
            metadata={'description':'Clinical notes embeddings'}
        )
        print(f"Collection '{collection_name}' created.\n")

    def add_notes(self, notes: List[Dict]) -> None:
        """Add clinical notes to the vector store.

        Args:
            notes: list of dicts, each with:
              - note_id: unique identifier
              - text: the clinical note text
              - metadata: dict with department, note_type, patient_id, etc.
        """
        ids = [note['note_id'] for note in notes]
        texts = [note['text'] for note in notes]
        metadatas = [note.get('metadata', {}) for note in notes]

        # Generate embeddings for all notes at once (batch = fast)
        embeddings = self.embedding_engine.embed_batch(texts, show_progress=True)

        self.collection.add(
                ids=ids,
            documents=texts,
            embeddings=embeddings.tolist(),
            metadatas=metadatas
        )

        print(f"Added {len(notes)} notes to vector store.")

    def search(self, query: str, top_k: int = 3,
                department_filter: Optional[str] = None) -> List[Dict]:
        """Semantic search over clinical notes.

        Args:
            query: natural language search query
            top_k: number of results to return
            department_filter: optional — only search within this department

        Returns:
            List of dicts with: note_id, text, metadata, similarity_score
        """
        # Generate query embedding
        query_embedding = self.embedding_engine.embed_text(query)

        # Build optional filter
        where_filter = None
        if department_filter:
            where_filter = {"department": department_filter}

        results = self.collection.query(
                query_embeddings = [query_embedding.tolist()],
                n_results = top_k,
                where = where_filter
        )

        # Format results
        formatted = []
        for i in range(len(results['ids'][0])):
            formatted.append({
                'note_id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'metadata': results['metadatas'][0][i] if results['metadatas'] else {},
                'distance': results['distances'][0][i] if results['distances'] else None,
            })

        return formatted
    
    
if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize vector store
    store = ClinicalVectorStore()

    # Prepare notes for insertion
    notes_for_store = []
    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])
        notes_for_store.append({
            'note_id': row['note_id'],
            'text': expanded,
            'metadata': {
                'department': row['department'],
                'note_type': row['note_type'],
                'patient_id': row['patient_id'],
            },
        })

    # Add to vector store
    store.add_notes(notes_for_store)

    # ── Search demos ──
    print(f"\n{'=' * 70}")
    print("VECTOR SEARCH OVER CLINICAL NOTES")
    print("=" * 70)

    queries = [
        ("patient with heart problems and chest pain", None),
        ("mental health crisis", None),
        ("diabetes management", None),
        ("breathing problems", "Pulmonology"),  # filtered by department
        ("post-surgical recovery", None),
    ]

    for query, dept_filter in queries:
        filter_label = f" [dept: {dept_filter}]" if dept_filter else ""
        print(f"\n  Query: \"{query}\"{filter_label}")
        print(f"  {'─' * 55}")

        results = store.search(query, top_k=3, department_filter=dept_filter)

        for rank, result in enumerate(results, 1):
            dept = result['metadata'].get('department', 'Unknown')
            preview = result['text'][:100].strip().replace('\n', ' ')
            distance = result.get('distance', 0)
            print(f"    #{rank} [{distance:.3f}] {result['note_id']} | {dept}")
            print(f"       {preview}...")
