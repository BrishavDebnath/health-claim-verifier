"""
Streamlit interface for the health claim verifier.

Run with:  streamlit run app.py
"""

import re
import time

import streamlit as st
import streamlit.components.v1 as components

import config
from predictor import BioBERTPredictor
from retriever import FactRetriever

st.set_page_config(
    page_title="Health Claim Verifier",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def load_system():
    # A fresh deployment has no model or evidence store yet: download both
    # from the GitHub release (checksummed). A local checkout that already
    # has them skips this.
    from tools.fetch_models import ensure_app_assets
    ensure_app_assets()
    return FactRetriever(), BioBERTPredictor()


st.title("Health Claim Verifier — RAG + BioBERT")
st.markdown(
    "Verifies **health claims** against an evidence base built from MedlinePlus "
    "(U.S. National Library of Medicine), with extra NCI and WHO material on "
    "cancer, then classifies each claim as *supported*, *contradicted*, or "
    "*insufficient evidence* using BioBERT fine-tuned on real fact-checked "
    "health claims. Not medical advice."
)

try:
    with st.spinner("Loading evidence store and model (the first start "
                    "downloads about 460 MB, which takes a minute)..."):
        retriever, predictor = load_system()
except Exception as exc:                                  # noqa: BLE001
    st.error("Startup failed.")
    st.code(str(exc))
    st.stop()

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("System")
    device = "GPU (CUDA)" if predictor.device.type == "cuda" else "CPU"
    st.info(f"**Device:** {device}")
    st.info(f"**Evidence chunks:** {retriever.doc_count}")
    st.caption(f"Labels: {', '.join(predictor.labels)}")

    st.header("Retrieval settings")
    threshold = st.slider(
        "Similarity threshold (cosine)",
        min_value=0.0, max_value=1.0,
        value=float(config.SIMILARITY_THRESHOLD), step=0.01,
        help="Cosine similarity a passage must reach to count as evidence. "
             "1.0 = identical, 0.0 = unrelated.",
    )
    top_k = st.slider("Passages to retrieve", 1, 8,
                      int(config.TOP_K_EVIDENCE))
    explain = st.checkbox(
        "Generate LIME explanation", value=True,
        help=f"Adds {predictor.lime_samples} forward passes "
             f"({'GPU' if predictor.device.type == 'cuda' else 'CPU'}). "
             "Slow on CPU.",
    )

    st.header("Scope")
    st.caption(
        "The evidence base is the summaries of about 1,000 MedlinePlus health "
        "topics (diseases, conditions, tests, treatments, nutrition and "
        "wellness), plus NCI and WHO pages on cancer and curated statements "
        "on alternative cancer therapies. MedlinePlus explains what is known "
        "rather than rebutting specific myths, so myth-style claims outside "
        "cancer often return *insufficient evidence*. Claims the evidence "
        "base does not cover also return *insufficient evidence*."
    )
    st.caption(
        "The classifier scores 72 macro-F1 on unseen real claims and makes "
        "mistakes even with the right evidence: in testing it labelled "
        "\"Vaccines cause autism\" *supported* although the retrieved "
        "passage says studies found no link. Read the evidence, not just "
        "the verdict."
    )

    st.header("Example claims")
    st.markdown(
        "- Antibiotics cure the flu\n"
        "- Regular exercise lowers blood pressure\n"
        "- Smoking causes lung cancer\n"
        "- Turmeric cures cancer\n"
        "- HPV infection can cause cervical cancer"
    )

# ------------------------------------------------------------------ input
st.markdown("---")
# One form: pressing Enter and clicking the button both submit, and the text
# stays in the box afterwards (clear_on_submit=False).
with st.form("claim_form", clear_on_submit=False, border=False):
    left, right = st.columns([3, 1], vertical_alignment="bottom")
    with left:
        user_claim = st.text_input(
            "Enter a health claim:",
            placeholder="e.g., Antibiotics cure the flu",
            help="Write the claim as a statement (\"Turmeric cures cancer\"), "
                 "not a question: the model was trained on statements.",
        )
    with right:
        verify = st.form_submit_button("Verify claim", type="primary",
                                       use_container_width=True)


BADGE = {
    "supported": ("Supported", st.success),
    "contradicted": ("Contradicted", st.error),
    "insufficient_evidence": ("Insufficient evidence", st.warning),
}
QUALITY_TEXT = {
    "HIGH": ("High evidence quality", st.success),
    "MEDIUM": ("Medium evidence quality", st.info),
    "LOW": ("Low evidence quality", st.warning),
    "NONE": ("No evidence retrieved", st.error),
}

if verify and user_claim.strip():
    user_claim = user_claim.strip()
    with st.container(border=True):
        st.caption("Results below are for this claim")
        shown = re.sub(r"([\\`*_{}\[\]()#+\-.!|>~<])", r"\\\1", user_claim)
        st.markdown(f"**“{shown}”**")
    started = time.time()
    try:
        with st.spinner("Retrieving evidence..."):
            evidence = retriever.retrieve_evidence(
                user_claim, top_k=top_k, threshold=threshold
            )
        spinner_text = ("Classifying and explaining..." if explain
                        else "Classifying...")
        with st.spinner(spinner_text):
            result = predictor.analyze_claim(user_claim, evidence, explain=explain)
        elapsed = time.time() - started

        st.caption(f"Completed in {elapsed:.1f} s on {predictor.device.type.upper()}")
        st.markdown("---")

        col1, col2 = st.columns([1, 1])

        with col1:
            text, renderer = BADGE.get(result.label, (result.label, st.info))
            renderer(f"### Verdict: {text}")

            if not result.model_ran:
                st.warning("**The classifier did not run.**")
                st.caption(result.note)
            else:
                st.markdown("#### Class probabilities")
                st.caption(
                    "Calibrated with temperature "
                    f"{config.CALIBRATION_TEMPERATURE:.2f}, fitted on held-out "
                    "real health claims. Calibration was measured with "
                    "fact-check and abstract evidence; with evidence "
                    "retrieved from this app's corpus, treat the "
                    "percentages as rough."
                )
                for label, score in result.confidence.items():
                    prefix = "**" if label == result.label else ""
                    st.progress(
                        min(max(score, 0.0), 1.0),
                        text=f"{prefix}{label}{prefix}: {score * 100:.1f}%",
                    )
                if result.note:
                    st.info(result.note)

            st.markdown("---")
            q_text, q_renderer = QUALITY_TEXT[result.quality]
            q_renderer(f"**{q_text}**")
            if result.mean_similarity is not None:
                st.caption(
                    f"Mean cosine similarity of retrieved evidence: "
                    f"{result.mean_similarity:.3f} "
                    f"(threshold {threshold:.2f})"
                )

            st.markdown("#### Retrieved evidence")
            if not result.evidence:
                st.warning(
                    "Nothing in the evidence base reached the threshold. "
                    "Lower the slider in the sidebar to inspect near misses, "
                    "or check whether the claim is within scope."
                )
            else:
                for i, item in enumerate(result.per_evidence, 1):
                    header = (f"**Passage {i}** — cosine "
                              f"{item['similarity']:.3f} · stance: "
                              f"{item['label']} ({item['confidence'] * 100:.0f}%)")
                    st.markdown(header)
                    st.markdown(f"> {item['text']}")
                    if item["is_cited"]:
                        st.caption(f"Source: {item['citation']}")
                    else:
                        st.caption(
                            "Source: curated statement, no citation attached "
                            "— see README, Known Limits."
                        )
                    if item["editorial_label"]:
                        st.caption(
                            f"Editorial flag on source sentence: "
                            f"{item['editorial_label']}"
                        )
                    st.caption(f"Retrieved by: {', '.join(item['retrieved_by'])}")
                    st.markdown("")

        with col2:
            st.markdown("### Explainability (LIME)")
            if not result.model_ran:
                st.info(
                    "No explanation — the classifier was not run because no "
                    "evidence was retrieved."
                )
            elif not explain:
                st.info("LIME disabled in the sidebar.")
            else:
                st.caption(
                    "Word-level attribution over the **full model input**, "
                    "which is the claim *and* the retrieved evidence. Evidence "
                    "contributes most of the tokens, so highlighted words are "
                    "mostly evidence words, not claim words. "
                    f"Computed from {predictor.lime_samples} perturbed samples"
                    + (" (reduced on CPU, so word weights are noisier)."
                       if predictor.device.type != "cuda" else ".")
                )
                components.html(result.explanation_html, height=600, scrolling=True)

            with st.expander("Exact string sent to the model"):
                st.code(result.input_text or "(model not run)")

    except Exception as exc:                              # noqa: BLE001
        st.error("Analysis failed.")
        st.exception(exc)

elif verify:
    st.warning("Enter a claim first.")

st.markdown("---")
st.markdown(
    "**How it works** — (1) hybrid retrieval: dense embedding search plus a "
    "full-text pass over the evidence store; (2) passages below the cosine "
    "threshold are discarded; (3) BioBERT classifies the claim against the "
    "surviving evidence, jointly and per passage; (4) LIME attributes the "
    "joint prediction to individual words. If step 2 leaves nothing, the "
    "system reports that instead of guessing."
)
