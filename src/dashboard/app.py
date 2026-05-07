# src/dashboard/app.py
# =============================================
# Clinical Notes Intelligence Dashboard
#
# A Streamlit web application that surfaces
# NLP/LLM insights from clinical notes.
#
# Run with: streamlit run src/dashboard/app.py
# =============================================

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from collections import Counter
import sys
import os

# Add project root to path so imports work
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from src.preprocessing.dataset import load_clinical_notes
from src.preprocessing.abbreviations import expand_abbreviations
from src.preprocessing.pipeline import preprocess_clinical_note
from src.ner.rule_based import extract_entities_rule_based
from src.classification.urgency_rules import classify_urgency


# ── PAGE CONFIG ──
st.set_page_config(
    page_title="Clinical Notes Intelligence",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CUSTOM CSS ──
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .metric-card {
        background: #f0f2f6;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
    }
    .urgent-badge {
        background: #ff4b4b;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
    .routine-badge {
        background: #21c354;
        color: white;
        padding: 4px 12px;
        border-radius: 12px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── CACHE DATA LOADING ──
# @st.cache_data prevents reloading data on every interaction.
# The data loads ONCE and is cached for the session.
# This is critical for performance — without it, every click
# would reload and reprocess all notes.
@st.cache_data
def load_and_process_data():
    """Load clinical notes and run preprocessing + NER + classification."""
    df = load_clinical_notes()

    all_entities = []
    all_classifications = []
    processed_notes = []

    for _, row in df.iterrows():
        expanded = expand_abbreviations(row['text'])

        # Preprocessing
        processed = preprocess_clinical_note(
            row['text'], expand_abbrevs=True,
            remove_stopwords=True, lemmatize=True
        )

        # NER
        entities = extract_entities_rule_based(expanded)
        for ent in entities:
            all_entities.append({
                'note_id': row['note_id'],
                'department': row['department'],
                'entity': ent['entity'],
                'label': ent['label'],
            })

        # Classification
        classification = classify_urgency(expanded)
        all_classifications.append({
            'note_id': row['note_id'],
            'department': row['department'],
            'note_type': row['note_type'],
            'patient_id': row['patient_id'],
            'urgency': classification['level'],
            'confidence': classification['confidence'],
            'word_count': processed['word_count'],
            'expanded_text': expanded,
        })

        processed_notes.append({
            'note_id': row['note_id'],
            'tokens_lemmatized': processed.get('tokens_lemmatized', []),
        })

    entities_df = pd.DataFrame(all_entities)
    classifications_df = pd.DataFrame(all_classifications)

    return df, entities_df, classifications_df, processed_notes


# ── LOAD DATA ──
df, entities_df, classifications_df, processed_notes = load_and_process_data()


# ── SIDEBAR ──
st.sidebar.markdown("## 🏥 Clinical Notes Intelligence")
st.sidebar.markdown("---")

# Department filter
departments = ["All"] + list(df['department'].unique())
selected_dept = st.sidebar.selectbox("Filter by Department", departments)

# Urgency filter
urgency_levels = ["All", "CRITICAL", "URGENT", "ROUTINE"]
selected_urgency = st.sidebar.selectbox("Filter by Urgency", urgency_levels)

# Apply filters
filtered_class = classifications_df.copy()
if selected_dept != "All":
    filtered_class = filtered_class[filtered_class['department'] == selected_dept]
if selected_urgency != "All":
    filtered_class = filtered_class[filtered_class['urgency'] == selected_urgency]

filtered_entities = entities_df.copy()
if selected_dept != "All":
    filtered_entities = filtered_entities[filtered_entities['department'] == selected_dept]

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Notes shown:** {len(filtered_class)} / {len(classifications_df)}")
st.sidebar.markdown(f"**Entities found:** {len(filtered_entities)}")


# ── MAIN CONTENT — TABS ──
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "🔬 Entity Explorer",
    "🚨 Urgency Triage",
    "📋 Note Viewer",
    "🔍 Semantic Search",
])


# ════════════════════════════════════════════
# TAB 1: OVERVIEW DASHBOARD
# ════════════════════════════════════════════
with tab1:
    st.markdown('<p class="main-header">Clinical Notes Overview</p>', unsafe_allow_html=True)

    # Top metrics row
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Notes", len(filtered_class))
    with col2:
        critical_count = len(filtered_class[filtered_class['urgency'] == 'CRITICAL'])
        st.metric("Critical Alerts", critical_count,
                   delta=None if critical_count == 0 else f"{critical_count} need review",
                   delta_color="inverse")
    with col3:
        st.metric("Entities Extracted", len(filtered_entities))
    with col4:
        avg_words = filtered_class['word_count'].mean()
        st.metric("Avg Note Length", f"{avg_words:.0f} words")

    st.markdown("---")

    # Charts row
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Notes by Department")
        dept_counts = filtered_class['department'].value_counts().reset_index()
        dept_counts.columns = ['Department', 'Count']
        fig_dept = px.bar(
            dept_counts, x='Department', y='Count',
            color='Department',
            color_discrete_sequence=px.colors.qualitative.Set2,
        )
        fig_dept.update_layout(showlegend=False, height=350)
        st.plotly_chart(fig_dept, use_container_width=True)

    with col_right:
        st.subheader("Urgency Distribution")
        urgency_counts = filtered_class['urgency'].value_counts().reset_index()
        urgency_counts.columns = ['Urgency', 'Count']
        color_map = {'CRITICAL': '#ff4b4b', 'URGENT': '#ffa500', 'ROUTINE': '#21c354'}
        fig_urgency = px.pie(
            urgency_counts, names='Urgency', values='Count',
            color='Urgency',
            color_discrete_map=color_map,
        )
        fig_urgency.update_layout(height=350)
        st.plotly_chart(fig_urgency, use_container_width=True)

    # Entity type distribution
    st.subheader("Entity Types Extracted")
    if not filtered_entities.empty:
        entity_counts = filtered_entities['label'].value_counts().reset_index()
        entity_counts.columns = ['Entity Type', 'Count']
        fig_entities = px.bar(
            entity_counts, x='Count', y='Entity Type',
            orientation='h',
            color='Count',
            color_continuous_scale='Blues',
        )
        fig_entities.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_entities, use_container_width=True)
    else:
        st.info("No entities found with current filters.")


# ════════════════════════════════════════════
# TAB 2: ENTITY EXPLORER
# ════════════════════════════════════════════
with tab2:
    st.markdown('<p class="main-header">Entity Explorer</p>', unsafe_allow_html=True)
    st.markdown("Browse all medical entities extracted from clinical notes.")

    if not filtered_entities.empty:
        # Entity type selector
        entity_types = ["All"] + list(filtered_entities['label'].unique())
        selected_type = st.selectbox("Filter by Entity Type", entity_types)

        display_entities = filtered_entities.copy()
        if selected_type != "All":
            display_entities = display_entities[display_entities['label'] == selected_type]

        # Show as interactive table
        st.dataframe(
            display_entities.reset_index(drop=True),
            use_container_width=True,
            height=400,
        )

        # Top entities chart
        st.subheader(f"Most Frequent Entities ({selected_type})")
        top_ents = display_entities['entity'].value_counts().head(15).reset_index()
        top_ents.columns = ['Entity', 'Count']
        fig_top = px.bar(top_ents, x='Count', y='Entity', orientation='h',
                         color='Count', color_continuous_scale='Viridis')
        fig_top.update_layout(height=400, yaxis={'categoryorder': 'total ascending'})
        st.plotly_chart(fig_top, use_container_width=True)
    else:
        st.info("No entities found with current filters.")


# ════════════════════════════════════════════
# TAB 3: URGENCY TRIAGE
# ════════════════════════════════════════════
with tab3:
    st.markdown('<p class="main-header">Urgency Triage Board</p>', unsafe_allow_html=True)
    st.markdown("Clinical notes classified by urgency level.")

    # Show critical notes prominently
    critical_notes = filtered_class[filtered_class['urgency'] == 'CRITICAL']
    if not critical_notes.empty:
        st.error(f"🚨 **{len(critical_notes)} CRITICAL note(s) require immediate review**")
        for _, note in critical_notes.iterrows():
            with st.expander(f"🔴 {note['note_id']} — {note['department']} "
                              f"(Patient: {note['patient_id']})"):
                st.write(note['expanded_text'][:500] + "...")
                st.caption(f"Confidence: {note['confidence']:.0%}")

    # Triage table
    st.subheader("All Notes — Triage Status")

    triage_display = filtered_class[['note_id', 'department', 'note_type',
                                       'urgency', 'confidence', 'word_count']].copy()
    triage_display.columns = ['Note ID', 'Department', 'Type', 'Urgency',
                               'Confidence', 'Words']

    st.dataframe(
        triage_display.reset_index(drop=True),
        use_container_width=True,
        height=400,
    )

    # Urgency by department
    st.subheader("Urgency Breakdown by Department")
    urgency_by_dept = filtered_class.groupby(['department', 'urgency']).size().reset_index(name='count')
    fig_stacked = px.bar(
        urgency_by_dept, x='department', y='count', color='urgency',
        color_discrete_map=color_map,
        barmode='stack',
    )
    fig_stacked.update_layout(height=350)
    st.plotly_chart(fig_stacked, use_container_width=True)


# ════════════════════════════════════════════
# TAB 4: NOTE VIEWER
# ════════════════════════════════════════════
with tab4:
    st.markdown('<p class="main-header">Clinical Note Viewer</p>', unsafe_allow_html=True)

    # Note selector
    note_ids = filtered_class['note_id'].tolist()
    if note_ids:
        selected_note = st.selectbox("Select a Note", note_ids)

        note_row = classifications_df[classifications_df['note_id'] == selected_note].iloc[0]
        original_row = df[df['note_id'] == selected_note].iloc[0]

        # Note metadata
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"**Department:** {note_row['department']}")
        with col2:
            st.markdown(f"**Type:** {note_row['note_type']}")
        with col3:
            urgency = note_row['urgency']
            color = {'CRITICAL': 'red', 'URGENT': 'orange', 'ROUTINE': 'green'}[urgency]
            st.markdown(f"**Urgency:** :{color}[{urgency}]")
        with col4:
            st.markdown(f"**Words:** {note_row['word_count']}")

        # Raw and expanded views
        view_mode = st.radio("View Mode", ["Expanded (abbreviations replaced)",
                                             "Raw (original text)"], horizontal=True)

        if view_mode.startswith("Expanded"):
            st.text_area("Note Text", note_row['expanded_text'], height=250)
        else:
            st.text_area("Note Text", original_row['text'], height=250)

        # Entities in this note
        note_entities = entities_df[entities_df['note_id'] == selected_note]
        if not note_entities.empty:
            st.subheader("Extracted Entities")
            st.dataframe(note_entities[['entity', 'label']].reset_index(drop=True),
                          use_container_width=True)
    else:
        st.info("No notes match the current filters.")


# ════════════════════════════════════════════
# TAB 5: SEMANTIC SEARCH
# ════════════════════════════════════════════
with tab5:
    st.markdown('<p class="main-header">Semantic Search</p>', unsafe_allow_html=True)
    st.markdown("Search clinical notes by meaning, not just keywords.")

    query = st.text_input("Enter your search query",
                           placeholder="e.g., 'patient with diabetes and poor medication adherence'")

    if query:
        # Use simple cosine similarity (no ChromaDB dependency for the dashboard)
        # This keeps the dashboard lightweight and fast to start
        from src.embeddings.embedding_engine import ClinicalEmbeddingEngine

        @st.cache_resource
        def get_embedding_engine():
            return ClinicalEmbeddingEngine()

        engine = get_embedding_engine()
        expanded_notes = [expand_abbreviations(row['text']) for _, row in df.iterrows()]

        results = engine.find_similar(query, expanded_notes, top_k=5)

        st.subheader(f"Top {len(results)} Results")
        for rank, (idx, score) in enumerate(results, 1):
            row = df.iloc[idx]
            note_class = classifications_df[classifications_df['note_id'] == row['note_id']].iloc[0]
            urgency = note_class['urgency']
            color = {'CRITICAL': 'red', 'URGENT': 'orange', 'ROUTINE': 'green'}[urgency]

            with st.expander(
                f"#{rank} — {row['note_id']} | {row['department']} | "
                f"Similarity: {score:.3f} | :{color}[{urgency}]"
            ):
                expanded = expand_abbreviations(row['text'])
                st.write(expanded[:500] + ("..." if len(expanded) > 500 else ""))

                # Show entities for this note
                note_ents = entities_df[entities_df['note_id'] == row['note_id']]
                if not note_ents.empty:
                    st.caption("Extracted entities:")
                    ent_display = ", ".join(
                        [f"**{e['entity']}** ({e['label']})"
                         for _, e in note_ents.iterrows()]
                    )
                    st.markdown(ent_display)
    else:
        st.info("Enter a query above to search clinical notes by meaning.")


# ── FOOTER ──
st.sidebar.markdown("---")
st.sidebar.markdown(
    "Built with Streamlit, Hugging Face Transformers, "
    "ChromaDB, and scikit-learn."
)
st.sidebar.markdown("**Healthcare NLP & LLM Project** — Module 7")