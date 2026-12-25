"""Streamlit demo: verify a scientific claim against the SciFact abstracts.

Run with ``streamlit run app.py``. Set ``FV_CONFIG`` to use another config file.
"""

from __future__ import annotations

import os
import time

import pandas as pd
import streamlit as st

from models.utils import resolve_device, set_seed
from src.config import ExperimentConfig, load_config
from src.display import (
    LABEL_NAMES,
    batch_rows,
    confidence_text,
    csv_safe,
    example_claims,
    headline_metrics,
    highlight_abstract,
    pipeline_summary,
    probability_rows,
    score_rows,
    subset_fallback,
    verdict_badge,
)
from src.inference import (
    MAX_BATCH_CLAIMS,
    MAX_CLAIM_CHARS,
    FactVerificationPipeline,
    InvalidClaimError,
    build_pipeline,
    parse_claims_file,
    validate_claim,
)
from src.preprocessing import SciFactData, load_processed

CONFIG_PATH = os.environ.get("FV_CONFIG", "configs/config.yaml")
FREE_TEXT_CLAIMS = (
    "Vitamin D supplementation reduces the risk of fractures in older adults.",
    "Smoking increases the risk of lung cancer.",
)
CUSTOM_EXAMPLES = {f"[free text] {claim}": claim for claim in FREE_TEXT_CLAIMS}
ENGLISH_ONLY = (
    "English claims only: the corpus and every model are English, so claims in other "
    "languages get unreliable verdicts."
)

st.set_page_config(page_title="SciFact Claim Verifier", page_icon=":microscope:", layout="wide")


@st.cache_resource(show_spinner="Loading models and the abstract index...")
def load_system(
    config_path: str,
) -> tuple[ExperimentConfig, SciFactData, FactVerificationPipeline, float]:
    """Load config, data and pipeline once per process; returns the load time in seconds."""
    start = time.perf_counter()
    cfg = load_config(config_path)
    set_seed(cfg.seed)
    data = load_processed(cfg.paths.processed_dir)
    pipeline = build_pipeline(cfg, data.documents)
    return cfg, data, pipeline, time.perf_counter() - start


def render_sidebar(
    cfg: ExperimentConfig, pipeline: FactVerificationPipeline, load_seconds: float, subset: bool
) -> None:
    """System card: components, sizes, fallbacks and held-out test metrics."""
    st.sidebar.header("System")
    info = pipeline.describe()
    rows = [
        {
            "stage": s,
            "model": i["backend"],
            "params (M)": round(i["parameters"] / 1e6, 1) if i["parameters"] else None,
            "fp32 MB": i["size_mb"],
            "fallback": i["fallback"],
        }
        for s, i in info.items()
    ]
    st.sidebar.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    total_params = sum(i["parameters"] or 0 for i in info.values())
    total_mb = sum(i["size_mb"] or 0 for i in info.values())
    c1, c2 = st.sidebar.columns(2)
    c1.metric("Parameters", f"{total_params / 1e6:.0f} M")
    c2.metric("Weights (fp32)", f"{total_mb:.0f} MB")
    st.sidebar.caption(f"Device: {resolve_device(cfg.device)} - loaded in {load_seconds:.1f} s")
    fallback = any(i["fallback"] for i in info.values())
    if fallback:
        st.sidebar.warning(
            "Some components run on offline fallbacks (see table); accuracy will be lower."
        )
    if fallback or subset:
        st.sidebar.info(
            "The held-out test scores in the README were measured with the fine-tuned "
            "models on the full SciFact corpus, which this session does not use, so they do "
            "not describe it."
        )
        return
    metrics = headline_metrics(cfg.paths.artifacts_dir / "metrics.json")
    if metrics:
        st.sidebar.subheader("Held-out test results")
        st.sidebar.caption("Official SciFact dev split (300 claims), see README.")
        for key, name in (
            ("abstract_label_f1", "Abstract label F1"),
            ("abstract_rationalized_f1", "Abstract rationalized F1"),
            ("sentence_label_f1", "Sentence selection+label F1"),
            ("claim_macro_f1", "Claim macro F1"),
        ):
            if key in metrics:
                st.sidebar.metric(name, f"{metrics[key]:.3f}")


def render_prediction(pipeline: FactVerificationPipeline, data: SciFactData, claim: str) -> None:
    """Verdict, probabilities, latency and highlighted evidence for one claim."""
    pred = pipeline.predict(claim)
    left, right = st.columns([2, 3])
    with left:
        st.markdown(f"### Verdict &nbsp; {verdict_badge(pred.label)}", unsafe_allow_html=True)
        st.metric("Confidence", confidence_text(pred))
        if pred.evidence_selected:
            st.bar_chart(
                pd.DataFrame(probability_rows(pred.probs)).set_index("label"),
                horizontal=True,
                height=180,
            )
        else:
            st.caption(
                "No sentence passed the rationale selector, so the verifier did not run and "
                "the verdict defaults to Not enough info."
            )
    with right:
        st.markdown("**Inference latency (ms)**")
        lat = pred.latency_ms
        cols = st.columns(len(lat))
        for col, (stage, ms) in zip(cols, lat.items(), strict=True):
            col.metric(stage, f"{ms:.0f}")
        top = [
            {"rank": r, "doc_id": d, "title": data.corpus[d].title}
            for r, d in enumerate(pred.ranking[:10], 1)
        ]
        with st.expander("Top-10 retrieved abstracts (after reranking)"):
            st.dataframe(pd.DataFrame(top), hide_index=True, width="stretch")

    st.subheader("Evidence from the verified abstracts")
    st.caption(
        "Highlighted sentences were selected as rationales; superscripts are selector scores."
    )
    for doc in pred.documents:
        title = f"#{doc.rank} {LABEL_NAMES[doc.label]} - {doc.title} (doc {doc.doc_id})"
        with st.expander(title, expanded=doc.label != "NEI" or doc.rank == 1):
            st.markdown(verdict_badge(doc.label), unsafe_allow_html=True)
            st.markdown(highlight_abstract(data.corpus[doc.doc_id], doc), unsafe_allow_html=True)
            a, b = st.columns(2)
            a.dataframe(pd.DataFrame(probability_rows(doc.probs)), hide_index=True, width="stretch")
            b.dataframe(pd.DataFrame(score_rows(doc)), hide_index=True, width="stretch")


def single_claim_tab(pipeline: FactVerificationPipeline, data: SciFactData) -> None:
    """Text input with example claims."""
    examples = {"(write your own claim)": ""} | example_claims(data.test) | CUSTOM_EXAMPLES
    choice = st.selectbox(
        "Example claims (gold labels come from the held-out test split)", list(examples)
    )
    text = st.text_area(
        "Claim",
        value=examples[choice],
        max_chars=MAX_CLAIM_CHARS,
        height=90,
        placeholder="e.g. Aspirin reduces the risk of myocardial infarction.",
        help=ENGLISH_ONLY,
    )
    st.caption(ENGLISH_ONLY)
    if st.button("Verify claim", type="primary"):
        try:
            claim = validate_claim(text)
        except InvalidClaimError as exc:
            st.error(str(exc))
            return
        with st.spinner("Retrieving evidence and verifying..."):
            try:
                render_prediction(pipeline, data, claim)
            except RuntimeError as exc:  # e.g. accelerator out of memory
                st.error(f"Inference failed: {exc}")


def batch_tab(pipeline: FactVerificationPipeline) -> None:
    """File upload of up to MAX_BATCH_CLAIMS claims with a downloadable result table."""
    st.write(
        f"Upload a `.txt` (one claim per line), `.csv` (column `claim`) or `.jsonl` file "
        f"with up to {MAX_BATCH_CLAIMS} claims in English."
    )
    upload = st.file_uploader("Claims file", type=["txt", "csv", "jsonl"])
    if upload is None:
        return
    try:
        raw = parse_claims_file(upload.name, upload.getvalue())
    except InvalidClaimError as exc:
        st.error(str(exc))
        return
    valid, rejected = [], []
    for line in raw:
        try:
            valid.append(validate_claim(line))
        except InvalidClaimError as exc:
            rejected.append({"claim": line[:120], "reason": str(exc)})
    if rejected:
        st.warning(f"{len(rejected)} line(s) skipped.")
        st.dataframe(pd.DataFrame(rejected), hide_index=True, width="stretch")
    if not valid:
        return
    with st.spinner(f"Verifying {len(valid)} claims..."):
        start = time.perf_counter()
        preds = pipeline.predict_many(valid)
        elapsed = time.perf_counter() - start
    rows = batch_rows(valid, preds)
    table = pd.DataFrame(rows)
    per_claim = 1000 * elapsed / len(valid)
    st.success(f"Verified {len(valid)} claims in {elapsed:.1f} s ({per_claim:.0f} ms/claim).")
    st.dataframe(table, hide_index=True, width="stretch")
    export = pd.DataFrame(csv_safe(rows)).to_csv(index=False)
    st.download_button("Download results (CSV)", export, "verdicts.csv", "text/csv")


def about_tab(cfg: ExperimentConfig, pipeline: FactVerificationPipeline, n_docs: int) -> None:
    """Short description of the pipeline as loaded in this session."""
    st.markdown(
        pipeline_summary(pipeline.describe(), cfg.paths.models_dir) + "\n\n"
        "**Labels.** *Supported* and *Refuted* need explicit evidence in the corpus; otherwise "
        "the system answers *Not enough info*. The corpus is limited to "
        f"{n_docs:,} biomedical abstracts, so claims outside it are expected to be NEI. "
        "Claims must be in English, like the corpus and the models. "
        "This is a research prototype, not medical advice."
    )


def main() -> None:
    """Page layout."""
    st.title("SciFact Claim Verifier")
    try:
        cfg, data, pipeline, load_seconds = load_system(CONFIG_PATH)
    except FileNotFoundError as exc:
        st.error(f"{exc}\n\nPrepare the data and models with `make data` and `make train`.")
        st.stop()
    n_docs = len(data.corpus)
    st.caption(
        f"Evidence retrieval + natural-language inference over {n_docs:,} scientific abstracts."
    )
    subset = subset_fallback(cfg.paths.processed_dir / "stats.json")
    if subset:
        st.warning(
            f"The SciFact download failed, so this demo uses the small offline sample in "
            f"`data/sample` ({n_docs:,} abstracts instead of the full corpus). Most claims "
            "will find no evidence; run `make data` with network access for the full corpus."
        )
    render_sidebar(cfg, pipeline, load_seconds, subset)
    single, batch, about = st.tabs(["Verify a claim", "Batch file", "About"])
    with single:
        single_claim_tab(pipeline, data)
    with batch:
        batch_tab(pipeline)
    with about:
        about_tab(cfg, pipeline, n_docs)


main()
