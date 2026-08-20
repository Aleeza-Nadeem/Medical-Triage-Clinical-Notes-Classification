import streamlit as st
import joblib
import pandas as pd
from sentence_transformers import SentenceTransformer

# -------------------------------------------------------------------
# 1. Page Configuration & Model Caching
# -------------------------------------------------------------------
st.set_page_config(
    page_title="BioBERT Medical Classifier", 
    page_icon="🏥", 
    layout="centered"
)

@st.cache_resource
def load_resources():
    # Cache models in memory so they don't reload on every button click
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
    "**Model:** BioBERT + Logistic Regression\n"
    "**Task:** Multi-class Medical Specialty Routing"
)

# -------------------------------------------------------------------
# 3. Main User Interface
# -------------------------------------------------------------------
st.title("🏥 Medical Specialty Classifier")
st.write("Paste a clinical progress note, discharge summary, or patient report below to predict the target medical department.")

raw_note = st.text_area(
    "Clinical Text Input:", 
    height=200, 
    placeholder="e.g., Patient presents with chest pain, shortness of breath, and abnormal ECG reading..."
)

if st.button("Classify Specialty", type="primary", use_container_width=True):
    if not raw_note.strip():
        st.warning("Please enter a valid clinical note before running inference.")
    else:
        with st.spinner("Generating BioBERT embeddings and scoring..."):
            # 1. Encode text to vector embedding
            embedding = sbert_model.encode([raw_note])
            
            # 2. Compute class probabilities
            probabilities = classifier.predict_proba(embedding)[0]
            classes = classifier.classes_
            
            # 3. Get primary prediction
            top_idx = probabilities.argmax()
            top_class = classes[top_idx]
            top_score = probabilities[top_idx]
            
            st.markdown("---")
            
            # 4. Display status based on threshold
            if top_score < confidence_threshold:
                st.warning(f"⚠️ **Low Confidence Prediction ({top_score*100:.1f}%)**: Flagged for manual clinical review.")
            else:
                st.success("✅ **High Confidence Specialty Assignment**")

            # 5. Key Metrics
            col1, col2 = st.columns(2)
            col1.metric("Predicted Department", top_class)
            col2.metric("Confidence Score", f"{top_score * 100:.2f}%")

            # 6. Top 5 Probability Chart
            top_5_indices = probabilities.argsort()[-5:][::-1]
            chart_data = pd.DataFrame({
                "Department": [classes[i] for i in top_5_indices],
                "Probability (%)": [round(probabilities[i] * 100, 2) for i in top_5_indices]
            }).set_index("Department")

            st.subheader("📊 Top Department Probabilities")
            st.bar_chart(chart_data)
