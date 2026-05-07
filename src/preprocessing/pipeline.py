import re
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from src.preprocessing.abbreviations import expand_abbreviations

# Initialize WordNetLemmatizer once
lemmatizer = WordNetLemmatizer()

# ── Clinical Stopwords ──
# Standard English stopwords MINUS negation words.
# "no", "not", "without" change medical meaning entirely.
# "patient has NO fever" ≠ "patient has fever"
NEGATION_WORDS = {'no','not','nor','neither', 'without', 'against', 'none'}
CLINICAL_STOPWORDS = set(stopwords.words('english')) - NEGATION_WORDS

def preprocess_clinical_note(
        text: str,
        expand_abbrevs: bool = True,
        remove_stopwords: bool = False,
        lemmatize: bool = False
) -> dict:
    """Full clinical text preprocessing pipeline.

    Produces multiple text versions for different downstream tasks:
      - raw:                 original text (for NER models trained on abbreviations)
      - expanded:            abbreviations replaced (for LLM summarization)
      - cleaned/cleaned_lower: normalized whitespace & punctuation (for classification)
      - tokens:              word-level tokens (for any token-based model)
      - sentences:           sentence-level splits (for NER, summarization)
      - tokens_no_stopwords: content words only (for topic modeling)
      - tokens_lemmatized:   root forms (for topic modeling, keyword extraction)

    Args:
        text: raw clinical note
        expand_abbrevs: whether to expand medical abbreviations
        remove_stopwords: whether to produce stopword-free tokens
        lemmatize: whether to produce lemmatized tokens

    Returns:
        dict with all text versions plus metadata
    """
    result = {}

    # Version 1: Raw text (preserve everything)
    result['raw'] = text.strip()

    # Version 2: Abbreviation to full-form
    expanded = expand_abbreviations(text) if expand_abbrevs else text
    result['expanded'] = expanded.strip()

    # Version 3: Cleaned
    # Collapsing all whitespaces into a single space
    cleaned = re.sub(r'\s+',' ', expanded)

    # Keep only word characters, spaces and meaningful punctuations
    cleaned = re.sub(r'[^\w\s\.\,\/\-\(\)]','', cleaned)
    result['cleaned'] = cleaned.strip()
    result['cleaned_lower'] = cleaned.strip().lower()

    # Version 4: Tokenize
    # Word tokenize intelligently
    tokens = word_tokenize(cleaned.lower())
    result['tokens'] = tokens

    # Version 5: Tokenize
    # Sentence tokenize intelligently
    result['sentences'] = sent_tokenize(expanded)

    # Version 6: Stopwords removed
    # For topic modeling: removing stopwords and words with less than 3 letters
    if remove_stopwords:
        result['tokens_no_stopwords'] = [
            t for t in tokens
            if t not in CLINICAL_STOPWORDS and len(t) > 2
        ]

    # Version 7: Lemmatize
    # Uses tokens_no_stopwords if available else tokens
    if lemmatize:
        source = result.get('tokens_no_stopwords', tokens)
        result['tokens_lemmatized'] = [lemmatizer.lemmatize(t) for t in source]

    # Metadata
    result['char_count'] = len(text)
    result['word_count'] = len(tokens)
    result['sentence_count'] = len(result['sentences'])

    return result


