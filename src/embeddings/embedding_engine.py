from sentence_transformers import SentenceTransformer
import numpy as np
from typing import Dict, List,Tuple

class ClinicalEmbeddingEngine:
    """Converts clinical text into vector embeddings.

    Uses the all-MiniLM-L6-v2 model — a compact (80MB) but
    effective embedding model that produces 384-dimensional vectors.

    For production with clinical text, you'd use:
      - "medicalai/ClinicalBERT" (trained on clinical notes)
      - "pritamdeka/BioBERT-mnli-snli-scinli-scitail-mednli-stsb"
    But all-MiniLM-L6-v2 is fast and good enough to demonstrate
    the full RAG pipeline.
    """
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """Load the embedding model.

        Args:
            model_name: sentence-transformers model identifier.
                        ~80MB download on first run.
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
        print(f"Model loaded. Embedding dimension: {self.embedding_dim}\n")

    def embed_text(self, text: str) -> np.ndarray:
        """Convert a single text to a vector embedding.

        Args:
            text: any text string

        Returns:
            numpy array of shape (embedding_dim,)
        """
        return self.model.encode(text, convert_to_numpy=True)
    
    def embed_batch(self, texts: List[str], batch_size: int = 32,
                     show_progress: bool = True) -> np.ndarray:
        """Convert multiple texts to embeddings efficiently.

        Batching is MUCH faster than encoding one at a time
        because the GPU/CPU can process multiple texts in parallel.

        Args:
            texts: list of text strings
            batch_size: how many texts to process at once
            show_progress: show a progress bar

        Returns:
            numpy array of shape (n_texts, embedding_dim)
        """
        return self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=show_progress,
            convert_to_numpy=True,
        )
    
    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute cosine similarity between two texts.

        Returns:
            Float between -1 and 1.
            1.0 = identical meaning
            0.0 = unrelated
           -1.0 = opposite meaning (rare in practice)
        """
        emb1 = self.embed_text(text1)
        emb2 = self.embed_text(text2)

        # Cosine similarity = dot product / (norm1 * norm2)
        cosine_sim = np.dot(emb1, emb2) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))
        return float(cosine_sim)
    
    def find_similar(self, query: str, documents: List[str],
                      top_k: int = 3) -> List[Tuple[int, float]]:
        """Find the most similar documents to a query.

        This is semantic search WITHOUT a vector database.
        Works fine for small datasets (<10,000 docs).
        For larger datasets, use ChromaDB (next section).

        Args:
            query: the search query
            documents: list of document texts
            top_k: how many results to return

        Returns:
            List of (document_index, similarity_score) tuples,
            sorted by similarity (highest first)
        """
        query_embedding = self.embed_text(query)
        doc_embeddings = self.embed_batch(documents, show_progress=False)

        # Compute cosine similarity with all documents
        similarities = np.dot(doc_embeddings, query_embedding) / (
            np.linalg.norm(doc_embeddings, axis=1) * np.linalg.norm(query_embedding)
        )

        # Get top_k indices sorted by similarity
        top_indices = np.argsort(similarities)[-top_k:][::-1]

        return [(int(idx), float(similarities[idx])) for idx in top_indices]
    
if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.abbreviations import expand_abbreviations

    df = load_clinical_notes()

    # Initialize embedding engine
    engine = ClinicalEmbeddingEngine()

    # Expand all notes
    expanded_notes = [expand_abbreviations(row['text']) for _, row in df.iterrows()]

    # ── Demo 1: Similarity between clinical concepts ──
    print("=" * 70)
    print("SEMANTIC SIMILARITY DEMO")
    print("=" * 70)

    similarity_tests = [
        ("chest pain radiating to left arm", "anginal symptoms with left-sided radiation"),
        ("chest pain radiating to left arm", "patient reports nausea and vomiting"),
        ("suicidal ideation with plan", "patient expressing desire to end life"),
        ("suicidal ideation with plan", "knee replacement surgery recovery"),
        ("diabetes with A1c of 9.8", "poorly controlled blood sugar"),
        ("diabetes with A1c of 9.8", "laceration to forehead"),
    ]

    for text1, text2 in similarity_tests:
        sim = engine.compute_similarity(text1, text2)
        bar = "█" * int(sim * 20)
        print(f"\n  \"{text1}\"")
        print(f"  \"{text2}\"")
        print(f"  Similarity: {sim:.3f} {bar}")

    # ── Demo 2: Semantic search over clinical notes ──
    print(f"\n{'=' * 70}")
    print("SEMANTIC SEARCH — Finding Similar Notes")
    print("=" * 70)

    queries = [
        "patient with heart problems and chest pain",
        "mental health crisis with suicidal thoughts",
        "diabetes management and blood sugar control",
        "breathing problems and lung disease",
        "post-surgical recovery and pain management",
    ]

    for query in queries:
        results = engine.find_similar(query, expanded_notes, top_k=3)

        print(f"\n  Query: \"{query}\"")
        for rank, (idx, score) in enumerate(results, 1):
            row = df.iloc[idx]
            print(f"    #{rank} [{score:.3f}] {row['note_id']} | {row['department']} | "
                    f"{row['note_type']}")