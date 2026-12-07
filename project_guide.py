"""Technical and educational pages displayed inside the Streamlit app."""

import streamlit as st


def render_overview(navigate_to):
    st.caption("NLP / REPRESENTATION LEARNING / MODEL INTERPRETATION")
    st.title("Mental Health in Words")
    st.markdown(
        "### A technical case study in text classification and explainability\n"
        "A two-stage text-classification experiment combining a pretrained "
        "**Sentence-BERT encoder**, a **Support Vector Machine** and a "
        "**neural classifier**. Explore the implementation, inspect the "
        "experimental evidence and understand what its explanations can — "
        "and cannot — tell us."
    )
    demo, technical = st.columns(2)
    demo.button(
        "Try the interactive demo",
        type="primary",
        use_container_width=True,
        on_click=navigate_to,
        args=("Interactive demo",),
    )
    technical.button(
        "Explore the implementation",
        use_container_width=True,
        on_click=navigate_to,
        args=("Technical deep dive",),
    )
    st.caption("Use the sidebar menu to explore all six sections.")
    st.warning(
        "This project classifies patterns associated with Reddit communities. "
        "Community membership is a proxy label, not a clinical diagnosis. "
        "The demo must not be used to assess someone's mental health."
    )
    columns = st.columns(3)
    columns[0].metric("Sentence representation", "384 dimensions")
    columns[1].metric("Classification pipeline", "2 stages")
    columns[2].metric("Multiclass categories", "5")
    st.subheader("The research question")
    st.write(
        "Can general-purpose sentence embeddings support a lightweight classifier "
        "that first separates AskReddit-like text from posts in mental-health-related "
        "communities, then distinguishes among five of those communities? "
        "How can the output be made understandable without overstating what "
        "the model has learned?"
    )
    st.code(
        "English text\n"
        "    ↓\n"
        "Sentence-BERT · all-MiniLM-L6-v2 · 384-dimensional embedding\n"
        "    ↓\n"
        "Binary SVM · neutral / mental-health-community label\n"
        "    ├── neutral → stop\n"
        "    └── positive → MLP · 256 → 128 → 5 classes\n"
        "                       ↓\n"
        "            Scores + heuristic keyword associations",
        language="text",
    )
    st.subheader("What this project demonstrates")
    left, right = st.columns(2)
    with left:
        st.markdown(
            "**Data & experimentation**\n"
            "- Exploratory analysis and class balancing through undersampling.\n"
            "- Stratified train/development/test partitions.\n"
            "- Comparison of classical classifiers and text representations.\n"
            "- Evaluation beyond accuracy with per-class precision, recall and F1."
        )
    with right:
        st.markdown(
            "**Engineering & critical analysis**\n"
            "- Transfer of pretrained representations to supervised tasks.\n"
            "- A cascaded inference pipeline deployed through Streamlit.\n"
            "- Inspectable scores and semantic keyword matching.\n"
            "- Explicit separation of associations, explanations and clinical claims."
        )
    st.subheader("Read the project in five minutes")
    st.markdown(
        "1. **Interactive demo** — run a synthetic English example and inspect the output.\n"
        "2. **Data & exploration** — inspect corpus balance and the reasoning "
        "behind the exploratory analyses.\n"
        "3. **Technical deep dive** — follow data preparation, training, architecture "
        "and recorded evaluation results.\n"
        "4. **Explainable AI** — learn why keyword similarity is useful but not a "
        "faithful attribution method.\n"
        "5. **Transformers & LLMs** — connect this encoder-based project to modern "
        "language models, without confusing classification with generation."
    )
    st.info(
        "Scope: frozen pretrained embeddings + supervised classifiers + heuristic "
        "interpretation. This implementation does not fine-tune the Transformer "
        "and does not use a generative LLM, RAG, SHAP or LIME."
    )


def render_data_exploration():
    import pandas as pd

    st.title("Data & exploratory analysis")
    st.write(
        "Before training a classifier, inspect the dataset's structure, imbalance "
        "and potential shortcuts. This page presents aggregate results and methods "
        "from the project materials, without displaying individual Reddit posts."
    )
    st.header("1 · From imbalanced communities to a balanced corpus")
    counts = pd.DataFrame({
        "Community": ["anxiety", "bpd", "bipolar", "depression", "schizophrenia"],
        "Before undersampling": [173990, 241116, 51112, 156972, 25365],
        "After undersampling": [25365] * 5,
    }).set_index("Community")
    first, second, third = st.columns(3)
    first.metric("Before balancing", "648,555")
    second.metric("Balanced corpus", "126,825")
    third.metric("Examples per category", "25,365")
    st.bar_chart(
        counts,
        x_label="Reddit community",
        y_label="Number of posts",
        stack=False,
    )
    st.caption(
        "Source: stored EDA.ipynb class-distribution output, after excluding "
        "mentalillness and before the classifiers remove empty full_text values. "
        "These aggregates are not recomputed from raw data at app startup."
    )
    st.markdown(
        "**Why undersampling?** The largest community would otherwise dominate "
        "a naive learner and an accuracy-only evaluation. Retaining the same "
        "number of examples per class gives equal representation in the "
        "experimental corpus.\n\n"
        "**Trade-off:** only about 19.6% of the five-community corpus is retained. "
        "This discards potentially useful examples and creates a class distribution "
        "that should not be mistaken for real-world prevalence. Class weighting "
        "would be a useful comparison, not a feature already evaluated here."
    )
    st.header("2 · Vocabulary as evidence about the corpus")
    st.write(
        "The analysis combines word clouds, frequent-word plots and explicit "
        "counts of selected terms. These reveal what communities discuss; "
        "they do not establish which words cause a classifier's decision."
    )
    st.table([
        {"Community": "anxiety", "Term": "panic", "Occurrences": 7269, "Posts containing term": 4320},
        {"Community": "bpd", "Term": "people", "Occurrences": 13567, "Posts containing term": 7263},
        {"Community": "bipolar", "Term": "manic", "Occurrences": 5764, "Posts containing term": 3935},
        {"Community": "depression", "Term": "alone", "Occurrences": 4031, "Posts containing term": 2930},
        {"Community": "schizophrenia", "Term": "voices", "Occurrences": 2828, "Posts containing term": 1663},
    ])
    st.caption(
        "Source: word_frequencies_per_disorder.tex, an aggregate table exported "
        "during the project. Occurrences count repeated tokens; posts containing "
        "a term count each post once. These are historical descriptive results."
    )
    st.info(
        "A frequent word is not necessarily a discriminative word. For example, "
        "a generic term such as 'people' may occur in many communities. "
        "Cross-class frequency comparisons and held-out prediction tests are "
        "needed before claiming predictive value."
    )
    st.header("3 · Post length and posting time")
    st.markdown(
        "The exploratory workflow measures character and word counts, summarizes "
        "them by community and examines UTC posting-hour distributions with "
        "histograms and normalized heatmaps. The written exploration report "
        "describes longer, more variable BPD posts and shorter schizophrenia "
        "posts as dataset-level observations.\n\n"
        "**Why this matters technically:** length can create a dataset shortcut "
        "and interacts with the encoder's finite context window. Hour-of-day "
        "plots can reveal collection patterns, but UTC timestamps alone cannot "
        "identify users' local schedules, symptoms or circadian rhythms."
    )
    st.caption(
        "Text is the only deployed input feature. Posting time, author information "
        "and explicit length features are not passed to either classifier."
    )
    st.header("4 · Semantic geometry with t-SNE")
    st.markdown(
        "The project samples **500 posts per community** (2,500 total), embeds "
        "their concatenated titles and bodies with SBERT, and projects the "
        "384-dimensional vectors to two dimensions using t-SNE with "
        "`perplexity=30`, `init='pca'` and `random_state=42`.\n\n"
        "**Question:** do nearby texts share semantic or topical patterns "
        "across the source labels? t-SNE emphasizes local neighborhoods. "
        "Cluster size, empty space and global inter-cluster distance in the "
        "plot should not be interpreted literally. A visually appealing "
        "projection is not a classification benchmark."
    )
    st.header("5 · Unsupervised topic discovery with LDA")
    st.markdown(
        "A separate **200-post-per-community sample** (1,000 posts total) is "
        "lowercased, stripped of non-letter characters and filtered for English "
        "stopwords and short tokens. `CountVectorizer(max_df=0.95, min_df=5)` "
        "builds a document-term count matrix. A five-topic "
        "`LatentDirichletAllocation` model then estimates document-topic mixtures "
        "and topic-word distributions.\n\n"
        "LDA assumes that documents mix latent topics and topics distribute "
        "probability over words. It is an exploratory bag-of-words model here, "
        "not part of the deployed SVM/MLP cascade."
    )
    st.latex(
        r"p(w\mid d)=\sum_{k=1}^{K}p(w\mid z=k)\,p(z=k\mid d),\quad K=5"
    )
    st.warning(
        "Choosing five topics does not establish a one-to-one relationship "
        "between topics and the five labels. Topic names are human "
        "interpretations; topics may reflect medication, relationships or "
        "platform vocabulary rather than diagnostic categories."
    )
    st.subheader("Evidence and provenance")
    st.markdown(
        "The corpus counts and procedures come from `EDA.ipynb`; the broader "
        "written interpretation comes from `exploratory_analysis_report.tex`. "
        "The t-SNE sampling procedure is also recorded in "
        "`tsne_similarity_analysis.py`. The vocabulary counts come from "
        "`word_frequencies_per_disorder.tex`. These supporting materials informed "
        "this case study; the demo does not rerun EDA or require these files "
        "on the deployment server."
    )


def render_engineering():
    st.title("Technical deep dive")
    st.write(
        "The workflow below is grounded in the project's EDA, binary-classification "
        "and multiclass-classification notebooks, together with the saved models "
        "used by this app."
    )
    st.header("1 · Data and target construction")
    st.markdown(
        "**Multiclass data.** Reddit post titles and bodies are concatenated. "
        "The EDA notebook excludes the generic `mentalillness` community and "
        "undersamples the remaining communities to the smallest class size "
        "with `random_state=42`. Empty concatenated texts are removed before "
        "classification. The five labels are `anxiety`, `bpd` (borderline personality "
        "disorder community), `bipolar`, `depression` and `schizophrenia`.\n\n"
        "**Binary data.** The notebook samples 10,000 AskReddit comments as label 0 "
        "after excluding missing bodies, the placeholder `Comment` and texts of "
        "30 characters or fewer. Label 1 combines 2,000 posts from each of the five "
        "communities, producing a balanced 20,000-example binary dataset.\n\n"
        "**Targets.** The multiclass notebook uses `LabelEncoder`; its category "
        "order corresponds to the app's five-label mapping. These targets encode "
        "the source community, not an independently verified condition."
    )
    st.warning(
        "Dataset caveat: the negative examples are comments from a different "
        "community, while positive examples combine post titles and bodies. "
        "The classifier may learn source, format or topic shortcuts rather than "
        "mental-health-specific signals. AskReddit is not verified to be symptom-free."
    )
    with st.expander("What the exploratory analysis investigates"):
        st.markdown(
            "The EDA notebook explores class distributions, vocabulary and word "
            "clouds, semantic projections with t-SNE and topic modelling with LDA. "
            "These are descriptive tools: visible clusters in a 2D projection "
            "are not proof that the original high-dimensional classes are separable. "
            "Balancing reduces majority-class dominance but discards data and "
            "does not reproduce real-world prevalence."
        )
    st.header("2 · From language to numerical features")
    st.markdown(
        "The deployed path uses `SentenceTransformer('all-MiniLM-L6-v2')` to map "
        "each full text to a **384-dimensional dense vector**. The pretrained "
        "encoder is kept fixed; the SVM and MLP learn from these embeddings.\n\n"
        "Unlike a sparse TF-IDF vector, a sentence embedding can place "
        "semantically related expressions near one another even without "
        "identical vocabulary. This does not guarantee robust understanding "
        "of negation, irony or out-of-domain language.\n\n"
        "The multiclass notebook also experiments with **TF-IDF**, capped at "
        "10,000 features with word unigrams and bigrams. Its cleaned-text path "
        "lowercases, removes non-letter characters and removes English "
        "stopwords and short tokens. The deployed SBERT path instead embeds "
        "the original concatenated text, without that TF-IDF cleaning."
    )
    st.latex(r"\mathbf{z} = f_{\mathrm{SBERT}}(x) \in \mathbb{R}^{384}")
    st.caption(
        "This encoder's configured window is 256 wordpiece tokens, including "
        "special tokens. Long inputs may be truncated; "
        "the demo does not implement document chunking or aggregation."
    )
    st.header("3 · Why two classifiers?")
    svm, mlp = st.columns(2)
    with svm:
        st.subheader("Stage A · Binary SVM")
        st.markdown(
            "The deployed artifact is `svm(default)_classifier.joblib`: "
            "an `SVC` with **RBF kernel**, `C=1.0`, `gamma='scale'` and "
            "probability estimates enabled.\n\n"
            "An SVM learns a separating decision boundary with a margin. "
            "The RBF kernel allows a nonlinear boundary in embedding space. "
            "`C` controls the trade-off between margin size and training errors; "
            "`gamma` controls the spatial reach of individual examples."
        )
    with mlp:
        st.subheader("Stage B · Multiclass MLP")
        st.markdown(
            "The deployed artifact is `mlp_classifier_sbert.joblib`: "
            "an `MLPClassifier` with hidden layers **(256, 128)**, "
            "`max_iter=300`, `early_stopping=True` and `random_state=42`.\n\n"
            "The network learns nonlinear transformations of the 384 input "
            "features and outputs probabilities across five labels. "
            "Early stopping uses an internal validation subset of the training "
            "partition, distinct from the explicit development set."
        )
    st.latex(
        r"\hat{y}(x) = \begin{cases}"
        r"\mathrm{neutral} & \text{if } g_{\mathrm{SVM}}(f(x))=0 \\"
        r"g_{\mathrm{MLP}}(f(x)) & \text{otherwise}"
        r"\end{cases}"
    )
    st.write(
        "The sentence embedding is computed once per request and reused by both "
        "stages. The MLP only runs after a positive binary decision. This makes "
        "the task decomposition explicit, but a false negative at stage A "
        "prevents stage B from recovering the correct category."
    )
    st.header("4 · Experimental protocol and recorded results")
    st.markdown(
        "Both classification notebooks use stratified **70% training / 15% "
        "development / 15% test** splits with `random_state=42`. Stratification "
        "approximately preserves class proportions in each partition. "
        "The binary notebook compares logistic regression, random forests, "
        "SVMs and MLPs, and separately explores SVM hyperparameters with a "
        "three-fold grid search."
    )
    st.table([
        {
            "Experiment": "Binary SVM (default), SBERT",
            "Evaluation": "Development · 3,000 examples",
            "Accuracy": "94.73%",
            "Macro F1": "0.9473",
        },
        {
            "Experiment": "Multiclass MLP (256, 128), SBERT",
            "Evaluation": "Development · 19,024 examples",
            "Accuracy": "75.05%",
            "Macro F1": "0.7505",
        },
    ])
    st.caption(
        "Source: stored classification-report outputs in BinaryClassifier.ipynb "
        "(model-comparison cell) and MulticlassClassifier.ipynb (SBERT MLP cell). "
        "These are historical notebook results, not evaluations rerun by this app "
        "or guarantees of the loaded artifacts' performance."
    )
    st.info(
        "Important distinction: the binary notebook's tuned SVM test result "
        "(95.37% accuracy) belongs to the separately saved "
        "svm(best)_classifier.joblib, not the default SVM loaded here. "
        "The displayed multiclass result is a development result, not a test result. "
        "No end-to-end evaluation of the deployed cascade is reported."
    )
    with st.expander("How does SBERT compare with the lexical baselines?"):
        st.table([
            {"Representation": "TF-IDF", "Classifier": "Logistic regression", "Development macro F1": 0.7411},
            {"Representation": "TF-IDF", "Classifier": "Multinomial Naive Bayes", "Development macro F1": 0.6864},
            {"Representation": "TF-IDF", "Classifier": "Random forest", "Development macro F1": 0.7088},
            {"Representation": "TF-IDF", "Classifier": "Linear SVM", "Development macro F1": 0.7286},
            {"Representation": "SBERT", "Classifier": "MLP (256, 128)", "Development macro F1": 0.7505},
        ])
        st.write(
            "Source: stored macro-F1 outputs in MulticlassClassifier.ipynb. "
            "The best lexical baseline is already competitive: the SBERT/MLP "
            "result is higher by 0.0094 macro F1, not a dramatic jump. "
            "Representation, preprocessing and classifier change together, so "
            "this comparison does not isolate the effect of embeddings. "
            "No statistical significance test or repeated-seed study is reported."
        )
    with st.expander("Multiclass development results by category"):
        st.table([
            {"Category": "anxiety", "Precision": 0.8645, "Recall": 0.8118, "F1": 0.8374},
            {"Category": "bpd", "Precision": 0.7547, "Recall": 0.7337, "F1": 0.7441},
            {"Category": "bipolar", "Precision": 0.7409, "Recall": 0.6544, "F1": 0.6949},
            {"Category": "depression", "Precision": 0.6985, "Recall": 0.7372, "F1": 0.7173},
            {"Category": "schizophrenia", "Precision": 0.7091, "Recall": 0.8155, "F1": 0.7586},
        ])
        st.write(
            "The lower recall for bipolar illustrates why one aggregate score "
            "is not enough: errors are not distributed equally across categories."
        )
    with st.expander("Metric intuition"):
        st.markdown(
            "- **Accuracy:** fraction of all predictions that are correct.\n"
            "- **Precision:** among predictions for a category, how many are correct?\n"
            "- **Recall:** among examples truly labelled with a category, how many "
            "does the model retrieve?\n"
            "- **F1:** harmonic mean of precision and recall.\n"
            "- **Macro F1:** unweighted average of per-class F1, giving every "
            "category equal importance."
        )
        st.latex(r"F_1 = \frac{2PR}{P+R}")
    st.header("5 · Serving and reproducibility")
    st.markdown(
        "- **Offline:** notebooks prepare data, compute embeddings, train classifiers "
        "and serialize them with Joblib.\n"
        "- **Online:** Streamlit loads the saved classifiers and pretrained encoder "
        "only when analysis is requested. `st.cache_resource` reuses these models "
        "across reruns; reading the project pages does not load the encoder.\n"
        "- **Runtime:** the first analysis can require downloading the pretrained "
        "encoder. Model loading or inference failures are surfaced rather than "
        "replaced with fabricated predictions.\n"
        "- **Dependencies:** the existing requirements file pins the ML stack. "
        "Only trusted Joblib artifacts should be loaded, since deserialization "
        "can execute code.\n"
        "- **Input handling:** the app has no explicit input logging or persistence "
        "code; the current result is kept in Streamlit session state for navigation. "
        "Text is still processed on the hosting server, so this is not a privacy "
        "or data-retention guarantee."
    )
    st.header("6 · What would strengthen the evidence?")
    st.markdown(
        "1. Audit duplicates and split by author or time to assess leakage and "
        "generalization beyond random splits.\n"
        "2. Evaluate the full cascade on a held-out dataset, reporting stage-wise "
        "and end-to-end errors with uncertainty intervals.\n"
        "3. Check calibration with reliability diagrams, Brier score and "
        "expected calibration error before interpreting scores as reliable probabilities.\n"
        "4. Test source shortcuts, subgroup performance, negation, paraphrases "
        "and out-of-domain inputs; add an abstention policy validated on development data.\n"
        "5. Version data, splits, encoder revision and artifacts together. "
        "A clinical application would require an entirely different validation "
        "and governance process."
    )


def render_xai(keywords_per_class):
    st.title("Explainable AI: interpretation without overclaiming")
    st.write(
        "Explainable AI (XAI) studies methods that help people understand model "
        "behavior. An explanation is useful only when its scope, assumptions "
        "and limitations are clear."
    )
    st.header("1 · A map of explanation methods")
    st.table([
        {
            "Distinction": "Local vs global",
            "Meaning": "One prediction vs behavior across many examples",
            "Example": "Token ablation vs aggregate error analysis",
        },
        {
            "Distinction": "Intrinsic vs post-hoc",
            "Meaning": "Readable model structure vs analysis after prediction",
            "Example": "Small decision tree vs surrogate explanation",
        },
        {
            "Distinction": "Model-specific vs model-agnostic",
            "Meaning": "Requires internals vs uses input/output access",
            "Example": "Gradient attribution vs perturbation-based analysis",
        },
    ])
    st.header("2 · What this app actually computes")
    st.markdown(
        "After the multiclass prediction, the app selects a **handwritten dictionary "
        "for the predicted label**. It finds exact, lowercase word matches and "
        "compares each input word's SBERT embedding with the dictionary words. "
        "For a word to appear as a semantic match, its maximum cosine similarity "
        "to a reference word must be **strictly greater than 0.6**. Exact matches "
        "are not repeated in the semantic list."
    )
    st.latex(
        r"s(w,c)=\max_{k\in K_c}"
        r"\frac{f(w)^\top f(k)}{\|f(w)\|_2\,\|f(k)\|_2}"
    )
    st.caption(
        "Kc is the reference dictionary for the predicted class c. "
        "Cosine similarity measures vector alignment, not causal influence."
    )
    with st.expander("Inspect the actual reference dictionaries"):
        st.json(keywords_per_class)
    st.warning(
        "This is a post-hoc association heuristic, not a faithful explanation "
        "of the SVM or MLP. The dictionaries do not enter either classifier. "
        "The heuristic never measures how changing a word changes the prediction."
    )
    st.header("3 · Why an attractive highlight can be misleading")
    st.markdown(
        "- **Label-conditioned confirmation:** the dictionary is selected after "
        "prediction, so matches can reinforce the predicted label without "
        "independently supporting it.\n"
        "- **Lost context:** embedding isolated words ignores their sentence-level "
        "role. “I am not scared” still contains an exact match for `scared`.\n"
        "- **Polysemy and generic words:** `high`, `people` or `real` can appear "
        "in unrelated everyday contexts.\n"
        "- **No signed contributions:** a match cannot distinguish supporting "
        "evidence from evidence against a class.\n"
        "- **Heuristic thresholds:** similarity > 0.6 and alternative-label score "
        "≥ 20% are display rules, not validated clinical cutoffs.\n"
        "- **Missing highlights are not missing evidence:** the dense embedding "
        "can drive a prediction even when no dictionary word matches."
    )
    st.header("4 · What stronger explanations would require")
    st.table([
        {
            "Method": "Token/span ablation",
            "Idea": "Remove or mask a span and re-run the full pipeline",
            "Caveat": "Perturbed text can become unnatural; the binary gate may change",
        },
        {
            "Method": "LIME",
            "Idea": "Fit a local surrogate to predictions on perturbed text",
            "Caveat": "Sensitive to sampling, neighborhood and random seed",
        },
        {
            "Method": "SHAP",
            "Idea": "Allocate contributions relative to a background/masking setup",
            "Caveat": "Cost and interpretation depend on feature and background choices",
        },
        {
            "Method": "Counterfactual examples",
            "Idea": "Find plausible edits that change a chosen output",
            "Caveat": "A changed label is not evidence of a clinical or causal change",
        },
    ])
    st.info(
        "These methods are future extensions, not implemented features. "
        "For this cascade, an explanation must specify whether it targets the "
        "binary gate, the MLP score or the complete pipeline."
    )
    st.subheader("Evaluate explanations, not just predictions")
    st.markdown(
        "**Faithfulness:** do highlighted spans actually affect the target output? "
        "**Stability:** do meaning-preserving paraphrases yield compatible explanations? "
        "**Comprehensibility:** can a reader understand the result without inferring "
        "a diagnosis? **Sensitivity checks:** compare attribution rankings with "
        "controlled deletions and inspect both successful and failed predictions. "
        "A plausible-looking explanation alone is not validation."
    )
    st.subheader("Further reading")
    st.markdown(
        "- [LIME — Ribeiro et al., 2016](https://arxiv.org/abs/1602.04938)\n"
        "- [SHAP — Lundberg & Lee, 2017](https://arxiv.org/abs/1705.07874)\n"
        "- [Attention is not Explanation — Jain & Wallace, 2019]"
        "(https://aclanthology.org/N19-1357/)"
    )


def render_llm_context():
    st.title("Transformers, sentence embeddings and LLMs")
    st.write(
        "This project sits in the pretrained-language-model ecosystem, but it "
        "does not generate text. Understanding that distinction explains both "
        "the architecture choice and its limitations."
    )
    st.header("1 · The Transformer building block")
    st.markdown(
        "A Transformer turns token representations into context-dependent "
        "representations using attention and feed-forward layers. Tokenization "
        "maps text to subword units; positional information lets the model "
        "distinguish their order. Self-attention relates tokens within the "
        "available context window."
    )
    st.latex(
        r"\mathrm{Attention}(Q,K,V)="
        r"\mathrm{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V"
    )
    st.caption(
        "Queries Q compare with keys K to weight values V. Multiple attention "
        "heads can learn different relationships. Attention weights alone "
        "are not a complete explanation of a final prediction."
    )
    st.header("2 · Encoder representations vs generative models")
    st.table([
        {
            "Aspect": "Typical role",
            "This project: sentence encoder": "Map a text to a reusable dense vector",
            "Generative LLM": "Produce a sequence of output tokens",
        },
        {
            "Aspect": "Output",
            "This project: sentence encoder": "384 numbers, then classifier labels and scores",
            "Generative LLM": "Generated text, potentially with structured output",
        },
        {
            "Aspect": "Task adaptation",
            "This project: sentence encoder": "Train SVM/MLP on frozen embeddings",
            "Generative LLM": "Prompting, retrieval, fine-tuning or combinations",
        },
        {
            "Aspect": "Main risks",
            "This project: sentence encoder": "Dataset shortcuts, drift, misclassification",
            "Generative LLM": "Those risks plus unsupported generated claims",
        },
    ])
    st.markdown(
        "**Sentence-BERT (SBERT)** adapts Transformer encoders to sentence-level "
        "representation learning so semantically similar texts can have nearby "
        "embeddings. This app uses the compact `all-MiniLM-L6-v2` model, with "
        "six Transformer layers and a 384-dimensional sentence representation. "
        "Pooling combines token representations into a fixed-length vector.\n\n"
        "**Transfer learning here** means reusing an already trained encoder. "
        "Only the downstream classifiers are trained on the project's labels. "
        "No Transformer fine-tuning, prompts, chat model or text-generation "
        "endpoint is part of the deployed inference pipeline."
    )
    st.header("3 · Why not use a generative LLM for everything?")
    st.write(
        "An embedding-plus-classifier design separates representation learning "
        "from the task-specific decision rule and produces a fixed output space. "
        "It can be evaluated with standard classification metrics without "
        "parsing free-form answers. A generative model may offer flexible "
        "instructions and fluent text, but that does not make its labels or "
        "explanations more reliable. Latency, cost, privacy and quality would "
        "need a controlled benchmark; this project does not report one."
    )
    st.header("4 · How LLMs could extend the project")
    st.markdown(
        "- **Prompted baseline:** compare a generative model against the existing "
        "classifiers on the same held-out split and label definitions, including "
        "invalid outputs and abstentions in evaluation.\n"
        "- **Parameter-efficient fine-tuning:** methods such as LoRA could adapt "
        "a suitable model, but would require additional training, evaluation "
        "and data-governance decisions.\n"
        "- **Retrieval-augmented generation (RAG):** retrieve vetted documentation "
        "to answer questions about the project with traceable sources. Retrieval "
        "can ground an answer but does not explain the classifier or guarantee truth.\n"
        "- **Narrative explanations:** an LLM could verbalize measured evidence "
        "from a real attribution method. It should not invent reasons based only "
        "on the predicted label."
    )
    st.warning(
        "A fluent rationale is not a faithful explanation. Generated text can "
        "sound convincing while being unsupported by the classifier's actual "
        "behavior. No generative extension listed here is currently implemented."
    )
    st.header("5 · Responsible scope")
    st.markdown(
        "Social-media labels do not establish diagnosis, severity or need for "
        "treatment. English Reddit data may not generalize across languages, "
        "cultures, populations or platforms. The five categories are neither "
        "exhaustive nor mutually exclusive in real life, even though the model "
        "predicts a single dataset label.\n\n"
        "A responsible next step is better evidence, not stronger product claims: "
        "document data provenance and usage permissions, evaluate leakage and "
        "bias, test out-of-distribution behavior and keep humans accountable "
        "for any consequential use."
    )
    st.subheader("Primary references")
    st.markdown(
        "- [Attention Is All You Need — Vaswani et al., 2017]"
        "(https://arxiv.org/abs/1706.03762)\n"
        "- [Sentence-BERT — Reimers & Gurevych, 2019]"
        "(https://aclanthology.org/D19-1410/)\n"
        "- [all-MiniLM-L6-v2 model card]"
        "(https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)\n"
        "- [Sentence-Transformers documentation](https://www.sbert.net/)\n"
        "- [scikit-learn model evaluation guide]"
        "(https://scikit-learn.org/stable/modules/model_evaluation.html)"
    )
