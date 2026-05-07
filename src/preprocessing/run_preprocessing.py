# Running the full pipeline on all notes

from src.preprocessing.dataset import load_clinical_notes
from src.preprocessing.pipeline import preprocess_clinical_note

def main():
    # Load clinical notes
    df = load_clinical_notes()

    # Process all notes through pipeline
    processed_notes = []
    for _, row in df.iterrows():
        processed = preprocess_clinical_note(
            row['text'],
            expand_abbrevs=True,
            remove_stopwords=True,
            lemmatize=True
        )

        # Carry over metadata from original rows
        processed['note_id'] = row['note_id']
        processed['department'] = row['department']
        processed['note_type'] = row['note_type']

        # Append to the processed notes list
        processed_notes.append(processed)

    # Display detailed results for the first one
    p = processed_notes[0]
    print(f"Note: {p['note_id']} | Dept: {p['department']} | Type: {p['note_type']}")
    print(f"Stats: {p['word_count']} words, {p['sentence_count']} sentences, {p['char_count']} chars")

    print(f"\nFirst 3 sentences (expanded — abbreviations replaced):")
    for i, sent in enumerate(p['sentences'][:3]):
        print(f"  {i+1}. {sent.strip()}")

    print(f"\nTokens (first 20):")
    print(f"  {p['tokens'][:20]}")

    print(f"\nTokens WITHOUT stopwords (first 20):")
    print(f"  {p['tokens_no_stopwords'][:20]}")

    print(f"\nTokens LEMMATIZED (first 20):")
    print(f"  {p['tokens_lemmatized'][:20]}")

    # ── Step 4: Corpus-wide statistics ──
    print("\n" + "=" * 60)
    print("CORPUS STATISTICS")
    print("=" * 60)

    total_words = sum(p['word_count'] for p in processed_notes)
    avg_words = total_words / len(processed_notes)

    print(f"Total notes:         {len(processed_notes)}")
    print(f"Total words:         {total_words:,}")
    print(f"Avg words per note:  {avg_words:.0f}")

    print(f"\nBy department:")
    for dept in df['department'].unique():
        dept_notes = [p for p in processed_notes if p['department'] == dept]
        dept_words = sum(p['word_count'] for p in dept_notes)
        dept_avg = dept_words / len(dept_notes)
        print(f"  {dept:<15} {len(dept_notes)} note(s), avg {dept_avg:.0f} words")

    print(f"\nBy note type:")
    for ntype in df['note_type'].unique():
        type_notes = [p for p in processed_notes if p['note_type'] == ntype]
        type_words = sum(p['word_count'] for p in type_notes)
        type_avg = type_words / len(type_notes)
        print(f"  {ntype:<20} {len(type_notes)} note(s), avg {type_avg:.0f} words")

    # ── Step 5: Verify abbreviation expansion is working ──
    print("\n" + "=" * 60)
    print("ABBREVIATION EXPANSION VERIFICATION")
    print("=" * 60)
    # Show the same sentence raw vs expanded for 3 notes
    for p in processed_notes[:3]:
        raw_first = p['raw'].split('\n')[0].strip()[:100]
        exp_first = p['expanded'].split('\n')[0].strip()[:100]
        print(f"\n  [{p['note_id']}] RAW:      {raw_first}...")
        print(f"  [{p['note_id']}] EXPANDED: {exp_first}...")

if __name__ == "__main__":
    main()


