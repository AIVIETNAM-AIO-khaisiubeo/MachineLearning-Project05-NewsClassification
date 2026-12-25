import sys
from unittest.mock import MagicMock
sys.modules["lzma"] = MagicMock()

# 2. Standard &amp; Third-Party Imports
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import scipy.special
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

MODELS_DIR = ROOT_DIR / "models"


st.set_page_config(
    page_title="20 Newsgroups Classification &amp; Analysis",
    page_icon="📰",
    layout="wide"
)


def load_model(filename: str):
    """
    Loads model pipeline directly from disk without caching.
    """
    path = MODELS_DIR / filename
    if path.exists():
        try:
            model = joblib.load(path)
            return model, filename
        except Exception as e:
            st.error(f"Failed to load model from {filename}: {e}")
    return None, filename

def get_prediction_probabilities(model, text: str):
    """
    Computes class probability distribution for both predict_proba and decision_function models.
    """
    classes = model.classes_
    
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba([text])[0]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function([text])
        probs = scipy.special.softmax(scores)[0]
    else:
        preds = model.predict([text])[0]
        probs = np.array([1.0 if c == preds else 0.0 for c in classes])
        
    return classes, probs

# -----------------------------------------------------------------------------
# Sidebar Configuration &amp; Model Selection
# -----------------------------------------------------------------------------
st.sidebar.title("⚙️ Model Configuration")

# 1. Resolution Switch (6 vs 20 classes)
num_classes = st.sidebar.radio(
    "Select Classification Resolution:",
    options=[6, 20],
    format_func=lambda x: f"{x} Topic_group" if x == 6 else f"{x} Newsgroups",
    index=0
)

# 2. Model Architecture Selection
model_choice = st.sidebar.selectbox(
    "Select Model Architecture:",
    options=[
        "Linear SVM",
        "Sentence Embeddings (MiniLM + LogReg)",
        "Logistic Regression",
        "Naive Bayes"
    ]
)

# 3. Exact File Naming Mapping
target_key = "topic_group" if num_classes == 6 else "newsgroup"

MODEL_FILE_MAP = {
    "Linear SVM": f"tfidf_linsvm_{num_classes}.joblib",
    "Sentence Embeddings (MiniLM + LogReg)": f"embed_minilm_logreg_{num_classes}.joblib",
    "Logistic Regression": f"tfidf_logreg_{num_classes}.joblib",
    "Naive Bayes": f"tfidf_nb_{num_classes}.joblib",
}


selected_filename = MODEL_FILE_MAP[model_choice]

# Load selected model directly on user change
model_pipeline, loaded_filename = load_model(selected_filename)

if model_pipeline is not None:
    st.sidebar.success(f"**Active Model**: `{loaded_filename}`")
else:
    st.sidebar.error("File not found.")

# -----------------------------------------------------------------------------
# Main Application UI
# -----------------------------------------------------------------------------
st.title("Newsgroup Text Classification &amp; Explainability")
st.markdown("Enter a news post below to predict its category and analyze feature importance.")

input_text = st.text_area(
    "Input News Post / Discussion Text:",
    height=180,
)

col_btn1, col_btn2 = st.columns([1, 4])
with col_btn1:
    predict_clicked = st.button("Predict Topic", type="primary", use_container_width=True)

if predict_clicked or input_text.strip():
    if not input_text.strip():
        st.warning("Please enter text.")
    elif model_pipeline is None:
        st.error(f"Error happened.")
    else:
        classes, probs = get_prediction_probabilities(model_pipeline, input_text)
        
        sorted_indices = np.argsort(probs)[::-1]
        top1_class = classes[sorted_indices[0]]
        top1_prob = probs[sorted_indices[0]]
        
        tab_pred, tab_explain = st.tabs(["Prediction &amp; Top-3 Probabilities", "Model Explainability (LIME / SHAP)"])
        
        with tab_pred:
            st.subheader("Classification Results")
            
            # KPI Cards
            kpi_col1, kpi_col2 = st.columns(2)
            with kpi_col1:
                st.metric("Predicted Category", str(top1_class).upper())
            with kpi_col2:
                st.metric("Model Confidence", f"{top1_prob:.1%}")
                
            st.markdown("---")
            st.subheader("Top-3 Predicted Probabilities")
            
            top3_indices = sorted_indices[:3]
            for idx in top3_indices:
                cls_name = classes[idx]
                prob = probs[idx]
                
                col_name, col_bar, col_pct = st.columns([2.5, 5, 1])
                with col_name:
                    st.write(f"**{cls_name}**")
                with col_bar:
                    st.progress(float(prob))
                with col_pct:
                    st.write(f"`{prob:.2%}`")
                    
        with tab_explain:
            st.subheader("Model Feature Explanation")
            
            # Dynamic check for teammate's LIME module
            try:
                from newsclf.explain import explain_instance_lime
                
                with st.spinner("Generating LIME feature attribution plot..."):
                    html_exp = explain_instance_lime(model_pipeline, input_text)
                    st.components.v1.html(html_exp, height=450, scrolling=True)
                    
            except (ImportError, AttributeError):
                st.info("This section is not yet written.")
           
                