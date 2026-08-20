import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer

# -------------------------------------------------------------------
# 1. Page Configuration & Resource Caching
# -------------------------------------------------------------------
st.set_page_config(
    page_title="BioBERT Medical Classifier", 
    page_icon="🏥", 
    layout="wide"
)

@st.cache_resource
def load_resources():
    sbert_model = SentenceTransformer('pritamdeka/S-BioBert-snli-multinli-stsb')
    classifier = joblib.load('biobert_medical_classifier.pkl')
    return sbert_model, classifier

with st.spinner("Loading BioBERT clinical models into memory..."):
    sbert_model, classifier = load_resources()

# -------------------------------------------------------------------
# 2. Sidebar Configuration
# -------------------------------------------------------------------
st.sidebar.header("⚙️ Application Settings")
confidence_threshold = st.sidebar.slider(
    "Flag Threshold (%)", 
    min_value=20, 
    max_value=70, 
    value=35,
    help="Predictions below this confidence level will trigger a human review alert."
) / 100.0

st.sidebar.markdown("---")
st.sidebar.info(
    "**Model:** BioBERT + Logistic Regression\n\n"
    "**Task:** Multi-class Medical Specialty Routing"
)

# -------------------------------------------------------------------
# 3. Main Navigation Tabs
# -------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🩺 Single Note Classifier", 
    "📁 Batch CSV Processing", 
    "📊 Model Insights & Metrics"
])

# ===================================================================
# TAB 1: Single Note Classifier (with Demo Buttons)
# ===================================================================
with tab1:
    st.subheader("Single Clinical Note Classification")
    st.write("Click a pre-set sample below or enter a custom clinical note.")

    # Demo Buttons
    demo_samples = {
        "Cardiovascular": "Patient presents with acute substernal chest pain radiating to the left jaw, severe shortness of breath, and diaphoresis. Elevated troponin levels and ST-segment elevation on 12-lead ECG.",
        "Neurology": "58-year-old female presenting with sudden onset left-sided facial droop, slurred speech, and right upper extremity weakness starting 90 minutes prior to arrival. Non-contrast CT scan of head ordered.",
        "Gastroenterology": "Patient underwent esophagogastroduodenoscopy (EGD) showing severe erosive esophagitis, Grade II hiatal hernia, and multiple antral mucosal ulcers. Biopsies taken for H. pylori screening.",
        "Orthopedic": "Patient sustained a closed displaced midshaft fracture of the right femur following a motor vehicle collision. X-rays confirm comminuted fracture lines; scheduled for open reduction and internal fixation."
    }

    col_btn1, col_btn2, col_btn3, col_btn4 = st.columns(4)
    
    # Session state handling for preset text insertion
    if "input_text" not in st.session_state:
        st.session_state["input_text"] = ""

    if col_btn1.button("❤️ Cardiology Sample"):
        st.session_state["input_text"] = demo_samples["Cardiovascular"]
    if col_btn2.button("🧠 Neurology Sample"):
        st.session_state["input_text"] = demo_samples["Neurology"]
    if col_btn3.button("🩺 Gastroenterology Sample"):
        st.session_state["input_text"] = demo_samples["Gastroenterology"]
    if col_btn4.button("🦴 Orthopedic Sample"):
        st.session_state["input_text"] = demo_samples["Orthopedic"]

    raw_note = st.text_area(
        "Clinical Text Input:", 
        value=st.session_state["input_text"],
        height=180, 
        placeholder="e.g., Patient presents with chest pain, shortness of breath, and abnormal ECG reading..."
    )

    if st.button("Classify Specialty", type="primary"):
        if not raw_note.strip():
            st.warning("Please enter a valid clinical note before running inference.")
        else:
            with st.spinner("Analyzing text with BioBERT..."):
                embedding = sbert_model.encode([raw_note])
                probabilities = classifier.predict_proba(embedding)[0]
                classes = classifier.classes_
                
                top_idx = probabilities.argmax()
                top_class = classes[top_idx]
                top_score = probabilities[top_idx]
                
                st.markdown("---")
                if top_score < confidence_threshold:
                    st.warning(f"⚠️ **Low Confidence Prediction ({top_score*100:.1f}%)**: Flagged for manual clinical review.")
                else:
                    st.success("✅ **High Confidence Specialty Assignment**")

                col_res1, col_res2 = st.columns(2)
                col_res1.metric("Predicted Department", top_class)
                col_res2.metric("Confidence Score", f"{top_score * 100:.2f}%")

                top_5_indices = probabilities.argsort()[-5:][::-1]
                chart_data = pd.DataFrame({
                    "Department": [classes[i] for i in top_5_indices],
                    "Probability (%)": [round(probabilities[i] * 100, 2) for i in top_5_indices]
                }).set_index("Department")

                st.subheader("📊 Top Department Probabilities")
                st.bar_chart(chart_data)

# ===================================================================
# TAB 2: Batch CSV Processing
# ===================================================================
with tab2:
    st.subheader("Batch Process Clinical Records")
    st.write("Upload a `.csv` file containing clinical notes to process multiple records simultaneously.")

    uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
    
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of Uploaded File:", batch_df.head(3))
        
        text_column = st.selectbox(
            "Select the column containing clinical text:", 
            options=batch_df.columns
        )
        
        if st.button("Run Batch Inference"):
            with st.spinner("Processing batch records through BioBERT..."):
                notes = batch_df[text_column].astype(str).tolist()
                embeddings = sbert_model.encode(notes, show_progress_bar=True)
                
                predictions = classifier.predict(embeddings)
                probs = classifier.predict_proba(embeddings)
                max_probs = probs.max(axis=1)
                
                batch_df["Predicted_Specialty"] = predictions
                batch_df["Confidence_Score"] = np.round(max_probs * 100, 2)
                batch_df["Requires_Review"] = max_probs < confidence_threshold
                
                st.success("Batch classification complete!")
                st.dataframe(batch_df.head(10))
                
                # Download Button
                csv_data = batch_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="📥 Download Classified CSV",
                    data=csv_data,
                    file_name="classified_medical_notes.csv",
                    mime="text/csv"
                )

# ===================================================================
# TAB 3: Model Insights & Metrics
# ===================================================================
with tab3:
    st.subheader("BioBERT Model Performance & Insights")
    
    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.metric("Cross-Validation Accuracy", "76.13%")
    col_m2.metric("Weighted F1-Score", "0.77")
    col_m3.metric("Evaluated Departments", f"{len(classifier.classes_)}")

    st.markdown("---")
    st.write("### Model Architecture & Data Hygiene Strategy")
    st.markdown("""
    * **Feature Extraction:** Pre-trained Biomedical Sentence-BERT (`pritamdeka/S-BioBert-snli-multinli-stsb`) capturing deep clinical semantics and contextual relationships.
    * **Classification Engine:** Multi-class Logistic Regression with `class_weight='balanced'` to prevent majority class dominance.
    * **Filtering Logic:** Dropped document structural labels (*Office Notes, Discharge Summaries*) and broad procedural categories (*Surgery*) to eliminate target overlap and ambiguous semantic features.
    """)
