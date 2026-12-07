"""Run the portfolio app with: streamlit run streamlit_file.py."""

import re
from pathlib import Path

import streamlit as st

from project_guide import (
    render_data_exploration,
    render_engineering,
    render_llm_context,
    render_overview,
    render_xai,
)


st.set_page_config(
    page_title="Mental Health NLP | Project Explorer",
    page_icon="🧠",
    layout="wide",
)

MULTI_CLASS_LABELS = ["anxiety", "bpd", "bipolar", "depression", "schizophrenia"]
KEYWORDS_PER_CLASS = {
    "anxiety": ["panic", "attack", "breath", "scared", "nervous"],
    "bpd": ["abandon", "people", "love", "hate", "relationship"],
    "bipolar": ["manic", "cycle", "energy", "mood", "high"],
    "depression": ["worthless", "hopeless", "tired", "alone", "empty"],
    "schizophrenia": ["voices", "paranoia", "hear", "real", "hallucination"],
}


@st.cache_resource
def load_models():
    import joblib
    from sentence_transformers import SentenceTransformer

    weights = Path(__file__).resolve().parent / "ModelsWeights"
    return (
        joblib.load(weights / "svm(default)_classifier.joblib"),
        joblib.load(weights / "mlp_classifier_sbert.joblib"),
        SentenceTransformer("all-MiniLM-L6-v2"),
    )


def predict_disorder(text):
    from sklearn.metrics.pairwise import cosine_similarity

    clf_bin, clf_multi, sbert_model = load_models()
    embedding = sbert_model.encode([text])
    pred_bin = clf_bin.predict(embedding)[0]
    proba_bin = clf_bin.predict_proba(embedding)[0][1]

    result = {
        "text": text,
        "detected": bool(pred_bin == 1),
        "confidence_binary": float(proba_bin),
    }
    if not result["detected"]:
        return result

    pred_multi = clf_multi.predict(embedding)[0]
    proba_multi = clf_multi.predict_proba(embedding)[0]
    pred_label = MULTI_CLASS_LABELS[pred_multi]
    words = re.findall(r"\b\w+\b", text.lower())
    matched_keywords = [w for w in KEYWORDS_PER_CLASS[pred_label] if w in words]
    semantic_keywords = []

    # Punctuation-only input has no tokens to compare.
    if words:
        word_embeddings = sbert_model.encode(words)
        key_embeddings = sbert_model.encode(KEYWORDS_PER_CLASS[pred_label])
        similarities = cosine_similarity(word_embeddings, key_embeddings).max(axis=1)
        semantic_keywords = list(dict.fromkeys(
            word for word, similarity in zip(words, similarities)
            if similarity > 0.6 and word not in matched_keywords
        ))

    result.update({
        "predicted_class": pred_label,
        "confidence_multiclass": {
            label: float(score)
            for label, score in zip(MULTI_CLASS_LABELS, proba_multi)
        },
        "matched_keywords": matched_keywords,
        "semantic_keywords": semantic_keywords,
        "related_conditions": {
            label: float(score)
            for label, score in zip(MULTI_CLASS_LABELS, proba_multi)
            if label != pred_label and score >= 0.2
        },
    })
    return result


def plot_confidences(conf_dict):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3))
    ax.barh(list(conf_dict), list(conf_dict.values()), color="#4F74D9")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Multiclass model probability")
    ax.set_title("Distribution across the five dataset categories")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def navigate_to(section):
    st.session_state["project_section"] = section


def render_demo():
    st.header("Try the classification pipeline")
    st.write(
        "Use an English text or a synthetic example to explore the two-stage "
        "classifier. The model learns Reddit community labels, not diagnoses."
    )
    st.warning(
        "Educational demo only — not a diagnostic, screening or crisis-support "
        "tool. A prediction cannot establish or rule out a mental health condition. "
        "Avoid entering personal, identifying or sensitive information."
    )
    with st.expander("How to read this experiment"):
        st.markdown(
            "1. Sentence-BERT embeds the text once.\n"
            "2. The SVM predicts the binary dataset label.\n"
            "3. Only a positive binary prediction activates the five-class MLP.\n"
            "4. Keyword matches illustrate lexical and semantic associations; "
            "they do **not** explain the classifier's actual decision.\n\n"
            "English is the intended input language. Very short texts, negation, "
            "sarcasm and long texts can produce misleading results."
        )

    st.caption("Synthetic examples — not real user posts or clinical test cases.")
    examples = st.columns(2)
    if examples[0].button("Use an everyday example", use_container_width=True):
        st.session_state["demo_text"] = (
            "I spent the afternoon cooking dinner and planning a weekend walk."
        )
        st.session_state.pop("demo_result", None)
    if examples[1].button("Use an emotional example", use_container_width=True):
        st.session_state["demo_text"] = (
            "I feel nervous about tomorrow and keep worrying about what might happen."
        )
        st.session_state.pop("demo_result", None)

    with st.form("analysis_form"):
        text = st.text_area(
            "English text to classify",
            key="demo_text",
            height=150,
            placeholder="Write a short, non-sensitive example in English…",
        )
        submitted = st.form_submit_button("Analyze text", type="primary")

    if submitted:
        st.session_state.pop("demo_result", None)
        if not text.strip():
            st.warning("Please enter a message first.")
        elif not re.search(r"\w", text):
            st.warning("Please include words, not only punctuation.")
        else:
            with st.spinner("Loading models and analyzing the text…"):
                st.session_state["demo_result"] = predict_disorder(text)

    result = st.session_state.get("demo_result")
    if result is None:
        st.info("Run an example to see predictions, model scores and keyword associations.")
        return

    st.divider()
    st.subheader("Model output")
    with st.expander("Text used for this result"):
        st.text(result["text"])
    st.metric(
        "SVM probability for the mental-health-community dataset label",
        f"{result['confidence_binary']:.1%}",
    )
    st.caption(
        "This is P(binary label = 1) from predict_proba, including when the predicted "
        "label is neutral. It is not the probability that a person has a condition. "
        "SVC.predict uses its decision rule; its label need not match a 0.5 "
        "threshold on the probability estimate."
    )
    if not result["detected"]:
        st.info(
            "Binary prediction: neutral / AskReddit-like text. "
            "The multiclass stage was not run. This does not rule out distress."
        )
        return

    st.markdown(f"**Predicted dataset category:** `{result['predicted_class']}`")
    plot_confidences(result["confidence_multiclass"])
    st.caption(
        "These scores come from the MLP after the binary gate opens. They sum to "
        "one across five mutually exclusive dataset labels; they are neither "
        "clinical probabilities nor measured end-to-end cascade confidence."
    )
    st.subheader("Explore keyword associations")
    st.info(
        "Heuristic interpretation aid, not feature attribution: the classifiers "
        "use sentence embeddings, not the keyword lists shown below. "
        "A match does not prove that a word caused the prediction."
    )
    exact, semantic = st.columns(2)
    with exact:
        st.markdown("**Exact dictionary matches**")
        st.write(", ".join(result["matched_keywords"]) or "No exact matches.")
    with semantic:
        st.markdown("**Semantic matches · cosine similarity > 0.6**")
        st.write(", ".join(result["semantic_keywords"]) or "No semantic matches.")
    if result["related_conditions"]:
        with st.expander("Other dataset labels with model score ≥ 20%"):
            for label, score in result["related_conditions"].items():
                st.write(f"- {label}: {score:.1%}")
            st.caption(
                "This threshold is a display heuristic, not evidence of "
                "comorbidity or a clinically validated cutoff."
            )
    st.caption("Open “Explainable AI” in the sidebar for the method and its limitations.")


with st.sidebar:
    st.title("🧠 Mental Health NLP")
    st.caption("An interactive machine-learning case study")
    section = st.radio(
        "Explore the project",
        ["Project overview", "Interactive demo", "Data & exploration", "Technical deep dive",
         "Explainable AI", "Transformers & LLMs"],
        key="project_section",
    )
    st.divider()
    st.markdown("**Stack**")
    st.caption("Sentence-Transformers · scikit-learn · Streamlit · Python")
    st.caption("Research prototype · English text · Non-clinical use")
    st.link_button(
        "View source on GitHub",
        "https://github.com/Alessandro-Ferranti/Mental-Health-in-Words",
    )

if section == "Project overview":
    render_overview(navigate_to)
elif section == "Interactive demo":
    render_demo()
elif section == "Data & exploration":
    render_data_exploration()
elif section == "Technical deep dive":
    render_engineering()
elif section == "Explainable AI":
    render_xai(KEYWORDS_PER_CLASS)
else:
    render_llm_context()

st.divider()
st.caption(
    "Portfolio research demo. Dataset labels describe Reddit communities, not "
    "verified medical conditions. Predictions and interpretation aids are not "
    "medical advice."
)
