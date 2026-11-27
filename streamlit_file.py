'''
TO RUN THE STREAMLIT APP, WE INFORM YOU HAVE TO WRITE THIS IN THE TERMINAL ONCE YOU'RE IN THE SAME DIRECTORY AS THIS FILE:
```bash
streamlit run streamlit_file.py
```
'''

import streamlit as st
import joblib
import re
import numpy as np
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
import matplotlib.pyplot as plt

# Load models
clf_bin = joblib.load("ModelsWeights/svm(default)_classifier.joblib")
clf_multi = joblib.load("ModelsWeights/mlp_classifier_sbert.joblib")
sbert_model = SentenceTransformer("all-MiniLM-L6-v2")
multi_class_labels = ['anxiety', 'bpd', 'bipolar', 'depression', 'schizophrenia']

# representative words for each class
keywords_per_class = {
    "anxiety": ["panic", "attack", "breath", "scared", "nervous"],
    "bpd": ["abandon", "people", "love", "hate", "relationship"],
    "bipolar": ["manic", "cycle", "energy", "mood", "high"],
    "depression": ["worthless", "hopeless", "tired", "alone", "empty"],
    "schizophrenia": ["voices", "paranoia", "hear", "real", "hallucination"]
}

# Personalized support phrases for each class
# These phrases are meant to provide comfort and validation to users who may be struggling with mental health issues.
# We remind they are not a substitute for professional help, but they can serve as a reminder that it's okay to seek support.
support_phrases = {
    "anxiety": "Take a deep breath. You're not alone, and your feelings are valid. 💙",
    "bpd": "Your emotions matter, and you're more than your worst days. 💛",
    "bipolar": "There’s strength in riding the waves. You're doing great. 💚",
    "depression": "Even the darkest moments pass. You're important. 💜",
    "schizophrenia": "Reality can be hard to trust. But you deserve compassion. 🧡"
}

# Predict function
def predict_disorder(text):
    # Embedding
    embedding = sbert_model.encode([text])

    pred_bin = clf_bin.predict(embedding)[0]
    # Get the probability of the positive class
    proba_bin = clf_bin.predict_proba(embedding)[0][1]

    if pred_bin == 0:
        return {
            "text": text,
            "detected": False,
            "confidence_binary": round(proba_bin, 3)
        }

    # Multi-class
    pred_multi = clf_multi.predict(embedding)[0]
    # Get the probabilities for all classes
    proba_multi = clf_multi.predict_proba(embedding)[0]
    # Get the predicted label
    pred_label = multi_class_labels[pred_multi]


    words = re.findall(r"\b\w+\b", text.lower())

    word_counter = Counter(words)
    matched_keywords = [w for w in keywords_per_class[pred_label] if w in word_counter]


    word_embeddings=sbert_model.encode(words)
    key_embeddings= sbert_model.encode(keywords_per_class[pred_label])
    # Calculate cosine similarity
    # between the word embeddings and the keyword embeddings
    #(cosine similarity is a measure of similarity betwen two non zero vectors)
    similarities=cosine_similarity(word_embeddings,key_embeddings)
    # Get the maximum similarity for each word
    max_similarities = similarities.max(axis=1)
    #Get the most semantically relevant words
    # (those with a similarity score above a 0.6 threshold)
    semantically_relevant_words =[words[i] for i, sim in enumerate(max_similarities) if sim > 0.6 and words[i] not in matched_keywords]

    secondary_matches ={
        label:round(score, 3)
        for label, score in zip(multi_class_labels, proba_multi)
        if label!= pred_label and score>= 0.2
    }

    return {
        "text": text,
        "detected": True,
        "predicted_class": pred_label,
        "confidence_binary":round(proba_bin, 3),

        "confidence_multiclass":{label: round(score, 3) for label, score in zip(multi_class_labels, proba_multi)},
        "support_text":support_phrases[pred_label],

        "matched_keywords":matched_keywords,
        "semantic_keywords": semantically_relevant_words,
        "related_conditions":secondary_matches
    }

# Plot confidence bar chart
def plot_confidences(conf_dict):
    fig, ax = plt.subplots()
    labels = list(conf_dict.keys())
    values = list(conf_dict.values())
    ax.barh(labels, values)
    ax.set_xlim([0, 1])
    ax.set_xlabel('Confidence ')
    ax.set_title('Confidence per class')
    st.pyplot(fig)

# Streamlit interface
st.set_page_config(page_title="Mental Health Classifier", page_icon="🧠")
st.title("🧠 Mental Health Classifier")
st.write("This tool analyzes your message and detects whether it contains signs of a mental health condition.")

text =st.text_area("Write something you'd like to analyze (e.g., a thought, a feeling, or a question):")

if st.button("Analyze"):
    if not text.strip():
        st.warning("Please enter a message first.")
    else:
        result = predict_disorder(text)
        if result["detected"]:
            st.markdown(f"### 🧠 Mental health indicators detected: {result['predicted_class'].capitalize()}")
            st.info(result["support_text"])

            st.write(f"**Detected category:** `{result['predicted_class'].capitalize()}`")
            st.write("**Confidence (binary):**", result["confidence_binary"], " ℹ️")
            st.caption("Probability that your sentence expresses *any* mental health condition (regardless of which one).")

            st.markdown("#### 📊 Class Confidence Scores")
            plot_confidences(result["confidence_multiclass"])
            st.caption("Confidence values assigned to each mental health condition by the classifier. Higher values suggest stronger alignment.")

            st.markdown("#### 🔍 Explanation of prediction")
            with st.expander("ℹ️ What does this mean?"):
                st.markdown(
                    "- **Matched keywords (exact):** Words from the user's text that directly match known markers for the detected condition.\n"
                    "- **Matched keywords (semantic):** Words that don't match exactly, but are **semantically close** (e.g., 'afraid' instead of 'scared').\n"
                )

            if result["matched_keywords"]:
                st.write("**Matched keywords (exact):**", ", ".join(result["matched_keywords"]))
            else:
                st.write("**Matched keywords (exact):** _none found_")

            if result["semantic_keywords"]:
                st.write("**Matched keywords (semantic):**", ", ".join(result["semantic_keywords"]))

            if result["related_conditions"]:
                st.markdown("#### 🧩 Related conditions (partial affinity)")
                st.caption("These are other disorders for which your text showed some degree of alignment (score ≥ 20%).")
                for condition, score in result["related_conditions"].items():
                    st.write(f"- {condition.capitalize()}: {score*100}%")

        else:
            st.markdown("### ✅ This post appears to be neutral.")
            st.success("No signs of a mental health condition were detected.")
            st.write("**Confidence (binary):**", result["confidence_binary"])