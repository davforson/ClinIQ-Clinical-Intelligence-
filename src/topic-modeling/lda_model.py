from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import LatentDirichletAllocation
from typing import List, Dict, Tuple
import numpy as np

class ClinicalLDA:
    """LDA topic modeling for clinical notes.

    Uses scikit-learn's LDA implementation, which is
    based on online variational Bayes — faster than
    the original Gibbs sampling approach for large datasets.
    """
    def __init__(self, n_topics: int = 5, random_state: int = 42):
        """Initialize the LDA pipeline.

        Args:
            n_topics: number of topics to discover. Choosing this
                      is more art than science:
                        Too few → topics are too broad ("medicine stuff")
                        Too many → topics fragment and overlap
                      Rule of thumb: start with sqrt(n_documents / 2)
                      For 10 notes: sqrt(10/2) ≈ 2-3. We use 5 for
                      demonstration since our notes span many departments.
            random_state: for reproducibility
        """
        # CountVectorizer converts text to word-count matrix.
        # Unlike TF-IDF, LDA works on RAW counts (it models word
        # frequency directly as part of its probabilistic framework).
        self.vectorizer = CountVectorizer(
            max_features= 5000,
            max_df= 0.9,
            min_df= 2,
            ngram_range=(1,2)
        )

        self.lda = LatentDirichletAllocation(
            n_components= n_topics,
            max_iter= 20,
            random_state=random_state,
            learning_method='online'
        )

        self.n_topics = n_topics
        self.is_fitted = False

    
    def fit(self, text: List[str]) -> None: 
        """Fit the topic model on a collection of texts.

        Args:
            texts: list of preprocessed clinical note texts.
                   Use the cleaned_lower version from Module 1
                   (stopwords can be included — LDA handles frequency
                   naturally, but lemmatized text works best).
        """
        # Convert text to word-document matrix
        self.doc_term_matrix = self.vectorizer.fit_transform(text)
        self.feature_names = self.vectorizer.get_feature_names_out()

        # Fit LDA
        self.doc_topic_matrix = self.lda.fit_transform(self.doc_term_matrix)

        self.is_fitted = True

    def get_topics(self, top_n_words: int = 10) -> List[Dict]:
        """Get the discovered topics with their top words.

        Returns:
            List of dicts, each with:
              - topic_id: integer topic number
              - top_words: list of (word, weight) tuples
              - label: auto-generated label from top 3 words
        """
        if not self.is_fitted:
            raise RuntimeError("Model not fitted. Call fit() first")
        
        topics = []
        for topic_idx, topic_weights in enumerate(self.lda.components_):
            # lda.components_ has shape (n_topics, n_words)
            # Each row is a topic, each value is how much that word
            # contributes to that topic.
            top_indices = topic_weights.argsort()[-top_n_words:][::-1]

            top_words = [
                (self.feature_names[i], round(topic_weights[i],2))
                for i in top_indices
            ]

            # Auto label from top 3 words
            label = " / ".join([w[0] for w in top_words[:3]])

            topics.append({
                'topic_id': topic_idx,
                'top_words': top_words,
                'label': label
            })

        return topics


    def get_document_topics(self, texts: List[str] = None) -> np.ndarray:
        """Get topic distribution for each document.

        Returns:
            numpy array of shape (n_documents, n_topics)
            Each row sums to 1.0 (probability distribution).

            doc_topics[0] = [0.05, 0.80, 0.05, 0.05, 0.05]
            means document 0 is 80% topic 1.
        """
        if texts is not None:
            dtm = self.vectorizer.transform(texts)
            return self.lda.transform(texts)
        return self.doc_topic_matrix
    
    def get_dominant_topic(self, doc_index: int) -> Dict:
        """Get the dominant topic for a specific document."""
        topic_probs = self.doc_topic_matrix[doc_index]
        dominant = np.argmax(topic_probs)

        return {
            'dominant_topic': int(dominant),
            'probability': round(float(topic_probs[dominant]),3),
            'all_probabilities': [round(float(p), 3) for p in topic_probs]
        }

if __name__ == "__main__":
    from src.preprocessing.dataset import load_clinical_notes
    from src.preprocessing.pipeline import preprocess_clinical_note

    df = load_clinical_notes()

    # Preprocess all notes — use lemmatized tokens joined back into strings
    # LDA works best on cleaned, lemmatized text
    processed_texts = []
    for _, row in df.iterrows():
        result = preprocess_clinical_note(
            row['text'],
            expand_abbrevs=True,
            remove_stopwords=True,
            lemmatize=True,
        )
        # Join lemmatized tokens back into a string for the vectorizer
        processed_texts.append(' '.join(result['tokens_lemmatized']))

    # Fit LDA
    lda = ClinicalLDA(n_topics=5)
    lda.fit(processed_texts)

    # Display discovered topics
    print("=" * 70)
    print("LDA TOPIC MODELING — DISCOVERED THEMES")
    print("=" * 70)

    topics = lda.get_topics(top_n_words=8)
    for topic in topics:
        words_display = ", ".join([f"{w[0]}" for w in topic['top_words']])
        print(f"\n  Topic {topic['topic_id']}: {topic['label']}")
        print(f"    Words: {words_display}")

    # Show which topic each note belongs to
    print(f"\n{'=' * 70}")
    print("DOCUMENT → TOPIC ASSIGNMENTS")
    print("=" * 70)

    for i, (_, row) in enumerate(df.iterrows()):
        dom = lda.get_dominant_topic(i)
        probs = dom['all_probabilities']
        probs_display = "  ".join([f"T{j}:{p:.0%}" for j, p in enumerate(probs)])

        print(f"\n  {row['note_id']} | {row['department']:<15} "
              f"→ Topic {dom['dominant_topic']} ({dom['probability']:.0%})")
        print(f"    All: {probs_display}")

