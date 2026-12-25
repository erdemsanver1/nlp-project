# Scientific Claim Verification with Evidence Retrieval (SciFact)

Two-stage fact verification: retrieve evidence abstracts for a scientific claim, select the
sentences that justify a verdict, and decide whether the evidence **supports** or **refutes**
the claim, or whether there is **not enough information**.

## Overview

Misinformation about health and science spreads faster than experts can check it. Automated
fact-checking can help triage claims, but only if it shows *why* it reached a verdict. This
project builds such a system for SciFact (Wadden et al., 2020): given a claim such as
"Aspirin reduces the risk of myocardial infarction", it must find the relevant abstracts among
5,183 biomedical papers, point to the rationale sentences, and label each abstract and the
claim as SUPPORT, CONTRADICT or NOT ENOUGH INFO (NEI).

The pipeline separates **evidence retrieval** from **claim verification** so that each stage
can be measured on its own. Retrieval fuses a sparse BM25 ranker (own sparse-matrix
implementation) with a dense bi-encoder (BGE-small) and reranks the candidates with an MS MARCO
cross-encoder. Inside each top abstract, a rationale selector fine-tuned on SciFact picks up
to three evidence sentences; a DeBERTa-v3 NLI cross-encoder fine-tuned on SciFact labels each
(evidence, claim) pair, and an aggregation module turns the abstract verdicts into a claim label.
It can combine several abstracts by relevance and confidence, but the decision rule tuned on
validation verifies only the top-ranked abstract, so in the evaluated system no verdicts are
combined.

Two baselines anchor the comparison: a fully lexical system (BM25, TF-IDF sentence selection and
a TF-IDF logistic-regression verifier) and the same retrieval with an off-the-shelf NLI model
used zero-shot. Every hyper-parameter, threshold and backbone choice is made on a validation
split carved from the official training claims; the official dev split serves as the held-out
test set because the official test labels are not public. Results come with paired-bootstrap
confidence intervals, McNemar tests and Holm-corrected p-values, six one-component ablations,
oracle analyses, seed variance and a categorised analysis of every test error.

A Streamlit demo exposes the whole pipeline (verdict, confidence, highlighted rationale
sentences, retrieval scores, per-stage latency and model sizes), and a CPU Docker image serves it
offline. Every component has an offline fallback (LSA instead of the bi-encoder, TF-IDF instead of
the neural selector and verifier), so the unit tests and the app run without network access.

## Installation

**Prerequisites:** Python 3.11+ (developed and tested with 3.11), about 5 GB of free disk space (1.4 GB Python environment, about 1 GB of pretrained weights, 2.3 GB of fine-tuned checkpoints including the search runs and the 8 MB dataset).
A GPU is optional: CUDA or Apple-silicon MPS are used automatically when present
(`device: auto` in the configs); everything also runs on CPU. LaTeX via
[tectonic](https://tectonic-typesetting.github.io/) is only needed to rebuild `report.pdf`.

**Setup:**

```bash
git clone https://github.com/erdemsanver1/nlp-project.git
cd nlp-project
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # runtime: pipeline + demo
pip install -r requirements-dev.txt      # + tests, notebooks, figures
make data                                # download SciFact (checksum-verified) + preprocess
make weights                             # fine-tuned weights from the GitHub release (SHA-256 verified)
```

`make weights` installs `verifier/`, `rationale_selector/` and `tfidf_verifier.joblib` from the
[weights-v1 release](https://github.com/erdemsanver1/nlp-project/releases/tag/weights-v1) into
`artifacts/models/` instead of retraining them; if the download or checksum fails it leaves
the directory untouched and the pipeline uses the pretrained zero-shot fallbacks.

`make help` lists every target; `make all` reproduces data, training, experiments, error
analysis, notebooks and the report end to end.

## Dataset

- **SciFact** (Wadden et al., 2020), official release
  `https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz`. Per the dataset's
  `LICENSE.md` (github.com/allenai/scifact), the claims and evidence annotations are CC BY 4.0
  and the abstracts in `corpus.jsonl`, taken from S2ORC, are ODC-By 1.0.
  `data/scripts/download_scifact.py` verifies the archive's SHA-256 and extracts only the four
  expected files into `data/raw/scifact/`.
- **Splits.** The official test labels are hidden, so the official **dev** split is the
  **test** set, used once at the end. The official train split is divided into `fit` (training)
  and `val` (all tuning) with a *grouped* split: claims that share a cited abstract stay on the
  same side, so validation scores are not inflated by abstracts seen in training.
- **Train/test abstract overlap.** The official splits share one corpus, and that grouping
  cannot be applied across them: 196 of the 300 test claims cite at least one abstract that a
  training claim (fit or val) also cites. For 123 of the 188 test claims with evidence, a gold
  abstract is cited by a training claim, and for 112 it is gold evidence for one. Test scores
  therefore include claims whose evidence abstracts already appeared, with other claims, in the
  training or tuning data; they are comparable to other results on the SciFact dev split but do
  not measure performance on unseen abstracts.

<!-- BEGIN:data -->
| split | claims | SUPPORT | CONTRADICT | NEI | evidence pairs |
| --- | ---: | ---: | ---: | ---: | ---: |
| train (fit) | 647 | 266 | 138 | 243 | 456 |
| validation | 162 | 66 | 35 | 61 | 108 |
| test = official dev | 300 | 124 | 64 | 112 | 209 |
<!-- END:data -->

- **Preprocessing** (`src/preprocessing.py`): Pydantic schema validation of every record,
  NFKC normalisation and whitespace collapsing (sentence positions are preserved because
  rationales refer to sentence indices), validation of every rationale index against the corpus,
  and the grouped split above. Outputs go to `data/processed/` together with `stats.json`.
- **Exploration:** `notebooks/exploration.ipynb` (label shares, lengths, evidence structure,
  rationale positions, claim/rationale lexical overlap, linguistic cues per label).
- **Offline fallback:** if the download fails, the deterministic subset in `data/sample/` (90
  train and 45 dev claims, their cited abstracts and 300 distractors, built by
  `data/scripts/make_sample.py`) is used instead and flagged with `SUBSET_FALLBACK`; every result
  in this README was computed on the **full** dataset (`"subset_fallback": false` in
  `data/processed/stats.json`).

## Model Architecture

```
claim ─► BM25 ──┐
                ├─► fusion (top-50) ─► cross-encoder rerank ─► top-k abstracts
claim ─► BGE ───┘                                                  │
                                         rationale selector (≤3 sentences per abstract)
                                                                   │
                                         NLI verifier: P(SUPPORT, CONTRADICT, NEI)
                                                                   │
                            abstract verdicts ─► aggregation ─► claim label + rationales
```

| Stage | Advanced system | Baselines / fallbacks |
|---|---|---|
| First-stage retrieval | linear fusion of min-max normalised BM25 and BGE-small cosine (or reciprocal-rank fusion) | BM25 only; LSA (TF-IDF + SVD) when the bi-encoder is unavailable |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2`, interpolated with the first-stage score | none |
| Rationale selection | MiniLM cross-encoder fine-tuned on SciFact rationale labels, threshold + top-3 | zero-shot MS MARCO cross-encoder; TF-IDF cosine |
| Verification | `cross-encoder/nli-deberta-v3-*` fine-tuned on SciFact (premise = evidence, hypothesis = claim) | zero-shot NLI; TF-IDF + logistic regression |
| Aggregation | rank-weighted vote among confident abstract verdicts; or max / top-1 | |

Code: `models/baseline.py` (BM25, TF-IDF, LSA), `models/advanced.py` (dense/hybrid retrieval,
batched and memoised cross-encoders, rationale selection, NLI, aggregation), `src/components.py`
(construction from config with fallbacks), `src/inference.py` (pipeline, input validation).

**Hyper-parameter tuning.** All values below were selected on the validation split
(`python -m src.experiments`); grids and scores are in `artifacts/metrics.json` → `tuning`
and `artifacts/training/`.

<!-- BEGIN:tuning -->
| component | selected value | selection metric | val score |
| --- | --- | --- | --- |
| BM25 | k1 = 1.2, b = 0.9 | val nDCG@10 | 85.6 |
| hybrid fusion | linear, α = 0.9 | val nDCG@10 | 91.0 |
| reranker | depth 50, weight 0.5 | val nDCG@10 | 92.4 |
| rationale threshold (fine-tuned) | 0.2 | val sentence F1 | 57.9 |
| verifier | nli-deberta-v3-xsmall, lr 2e-05 | val pair macro-F1 | 72.5 |
| TF-IDF LR | C = 0.01 | val pair macro-F1 | 43.6 |
| decision rule | 1 abstracts, threshold 0.3, top1 | val abs. label F1 | 63.2 |
<!-- END:tuning -->

## Training

```bash
python train.py --config configs/baseline.yaml           # TF-IDF + LR verifier (C grid on val)
python train.py --config configs/config.yaml --component rationale
python train.py --config configs/config.yaml --component verifier --tune
# or simply: make train
```

- **Rationale selector:** binary cross-encoder on every (claim, sentence) pair of the cited
  abstracts of the `fit` claims (BCE loss, 2 epochs, lr 2e-5, best epoch on val).
- **Verifier:** three-way NLI cross-encoder initialised from an MNLI checkpoint so the label
  head starts aligned (entailment→SUPPORT, contradiction→CONTRADICT, neutral→NEI). Positives are
  gold rationales, single partial rationales and gold + one distractor sentence; NEI examples
  are the claim's most similar sentences from cited non-evidence abstracts, from non-rationale
  sentences, and from BM25-retrieved non-gold abstracts. AdamW, linear warm-up, gradient
  clipping, frozen embedding matrix, 3 epochs, best epoch on val.
- **BM25 setting used for training data.** Both verifiers, the TF-IDF one and the fine-tuned
  NLI one (including the seed re-runs), were trained before BM25 was tuned, so their
  BM25-retrieved NEI negatives were mined with the default b = 0.75 instead of the tuned
  b = 0.9 (k1 = 1.2 in both). All evaluation uses b = 0.9. The two settings share 95.9% of the
  top-5 abstracts the negatives are drawn from (3,878 of 4,045 over the 809 fit+val claims); the
  verifiers were not retrained.
- **Search:** both DeBERTa-v3 backbones (xsmall, small) at lr 2e-5, then lr ∈ {1e-5, 3e-5} for
  the better one; the selected setting is re-trained with seeds 43 and 44 for variance.
- **Reproducibility:** seeds fixed (`seed: 42`), exact package versions pinned, all values in
  `configs/*.yaml`. Apple-silicon runs cap the MPS allocator (`train.py`) and recompute
  activations only for long batches, so training fits in 16 GB of unified memory; MPS kernels
  are not bit-deterministic, so re-training may move scores slightly.

## Evaluation

```bash
python -m src.experiments --config configs/config.yaml   # -> artifacts/metrics.json, predictions
python -m src.error_analysis --config configs/config.yaml
python -m src.reporting --config configs/config.yaml     # report tables/figures + this README's tables
```

**Metrics and why.**
- *Retrieval* (claims with evidence): Recall@k and Hit@k (does the gold abstract reach the
  verifier?), nDCG@10 and MRR (ranking quality). Measured separately from verification.
- *Official SciFact metrics*: abstract-level **label-only F1** (right abstract, right label) and
  **rationalized F1** (plus a complete gold rationale among the first three sentences);
  sentence-level **selection F1** and **selection+label F1**. These reward evidence, not just
  labels.
- *Claim level*: accuracy and macro-F1 over SUPPORT/CONTRADICT/NEI (macro because CONTRADICT is
  the minority class), and a FEVER-style strict score (right label and, for non-NEI claims, a
  complete gold rationale).
- *Significance*: paired bootstrap over claims (5,000 resamples) for differences and 95% CIs,
  exact McNemar on claim correctness, Holm correction across comparisons.

**Main results (test = official dev split, ×100).**

<!-- BEGIN:main -->
| system | Abs. label F1 | Abs. rationalized F1 | Sent. selection F1 | Sent. sel.+label F1 | Claim acc. | Claim macro-F1 | FEVER score |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: BM25 + TF-IDF logistic regression | 35.7 | 27.5 | 23.5 | 16.1 | 46.7 | 42.8 | 31.3 |
| Baseline 2: BM25 + zero-shot NLI | 36.8 | 34.3 | 23.1 | 19.5 | 52.7 | 50.6 | 48.0 |
| **Advanced** (hybrid + rerank + fine-tuned selector & NLI) | 57.5 | 52.7 | 44.0 | 38.7 | 69.7 | 67.6 | 61.7 |
|   95% CI of advanced | [50.4, 64.4] | [45.6, 59.5] | [38.6, 49.3] | [32.9, 44.4] | [64.3, 74.7] | [61.8, 73.1] | [56.0, 67.3] |
<!-- END:main -->

<!-- BEGIN:significance -->
| advanced vs | Δ abs. label F1 [95% CI] | p (Holm) | Δ claim macro-F1 | p (Holm) | McNemar (only adv. / only base correct) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline 1: BM25 + TF-IDF logistic regression | +21.8 [+14.3, +29.2] | <0.001 | +24.8 | <0.001 | 109 / 40, p=<0.001 |
| Baseline 2: BM25 + zero-shot NLI | +20.8 [+13.5, +28.1] | <0.001 | +17.0 | <0.001 | 81 / 30, p=<0.001 |
<!-- END:significance -->

**Retrieval (test).**

<!-- BEGIN:retrieval -->
| retriever | R@1 | R@3 | R@10 | R@20 | nDCG@10 | MRR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BM25 | 70.0 | 80.2 | 90.8 | 94.0 | 80.6 | 78.0 |
| Dense (BGE-small) | 75.2 | 86.6 | 95.7 | 97.4 | 86.4 | 84.2 |
| Hybrid | 75.7 | 88.9 | 95.7 | 98.2 | 87.0 | 85.1 |
| Hybrid + cross-encoder | 78.5 | 90.5 | 97.8 | 98.7 | 89.4 | 87.0 |
<!-- END:retrieval -->

**Ablations (test, ×100; difference to the full system in parentheses).** Each variant changes one
component; its decision thresholds are re-tuned on validation.

<!-- BEGIN:ablation -->
| variant | Abs. label F1 | Abs. rat. F1 | Sent. sel.+label F1 | Claim macro-F1 | p (Holm), abs. label |
| --- | ---: | ---: | ---: | ---: | ---: |
| full advanced system | 57.5 | 52.7 | 38.7 | 67.6 |  |
| BM25 instead of hybrid retrieval | 53.6 (-3.9) | 49.7 (-3.0) | 36.2 (-2.5) | 65.1 (-2.5) | 0.155 |
| Dense instead of hybrid retrieval | 57.4 (-0.2) | 52.5 (-0.2) | 38.8 (+0.1) | 68.3 (+0.6) | 1.000 |
| No cross-encoder reranker | 57.6 (+0.1) | 52.6 (-0.1) | 38.7 (+0.0) | 65.7 (-2.0) | 1.000 |
| Zero-shot rationale selector | 53.2 (-4.3) | 47.9 (-4.8) | 31.6 (-7.1) | 61.1 (-6.5) | 0.218 |
| Whole abstract as evidence | 40.6 (-16.9) | 9.0 (-43.7) | 16.0 (-22.7) | 53.6 (-14.0) | <0.001 |
| Zero-shot NLI verifier | 41.7 (-15.8) | 39.3 (-13.4) | 28.4 (-10.3) | 53.9 (-13.7) | <0.001 |
<!-- END:ablation -->

**Error analysis** (`artifacts/error_analysis.{json,csv,md}`, `notebooks/analysis.ipynb`): every
test error of the advanced system, at the level of claim-abstract pairs, is assigned the first
pipeline stage that failed and tagged with linguistic phenomena. Categories are assigned by
deterministic rules in code (`classify_gold_pair` in `src/error_analysis.py`), not by hand. For
each gold pair the checks run in this order, and the first failure wins: (1) retrieval: the
abstract was not verified (never retrieved, demoted by the reranker, or below the verified
cut-off); (2) label: it was verified but predicted NEI (*false NEI* if a gold rationale sentence
was selected, otherwise *rationale miss*) or given the opposite label; (3) rationale: the label is
right but no complete gold rationale set is among the selected sentences. Non-gold abstracts that
received SUPPORT/CONTRADICT count as *wrong abstract* or, for claims without any evidence,
*spurious NEI claim*. Phenomenon tags come from regular expressions, also in that module.

<!-- BEGIN:errors -->
| category | errors | share | definition |
| --- | ---: | ---: | --- |
| Ranking cutoff | 52 | 34.2% | gold abstract retrieved but ranked below the verified top-k |
| Spurious NEI claim | 25 | 16.4% | verdict asserted for a claim with no gold evidence |
| Rationale miss | 20 | 13.2% | abstract verified but no gold rationale sentence selected |
| Wrong abstract | 16 | 10.5% | verdict asserted on a non-evidence abstract (claim has evidence elsewhere) |
| Label flip | 15 | 9.9% | opposite verdict (SUPPORT vs CONTRADICT) |
| False NEI | 9 | 5.9% | gold rationale (partly) selected but verdict NEI |
| Incomplete rationale | 9 | 5.9% | correct label but no complete gold rationale in top-3 sentences |
| Rerank demotion | 5 | 3.3% | gold abstract in first-stage top-k but reranked out of it |
| Retrieval miss | 1 | 0.7% | gold abstract not among first-stage candidates |

Total: 152 errors (claim-abstract pairs) involving 118 test claims.
<!-- END:errors -->

**Analysis of the results.**

- **The advanced system clearly beats both baselines.** Abstract-level label F1 rises from
  35.7 (lexical) and 36.8 (zero-shot NLI) to 57.5, and claim macro-F1 from 42.8 / 50.6 to 67.6;
  every difference is significant after Holm correction (paired bootstrap p < 0.001), and McNemar
  counts 109 vs 40 and 81 vs 30 claims labelled correctly by only one of the two systems.
- **Fine-tuned verification drives the measured gain.** Only two ablations are significant on the
  abstract-level metric: replacing the fine-tuned verifier with the zero-shot model (−15.8) and
  feeding whole abstracts instead of selected rationales (−16.9; rationalized F1 collapses to 9.0
  because the official metric only credits the first three sentences). The zero-shot rationale
  selector costs 7.1 points of sentence selection+label F1 (significant) but 4.3 abstract-label
  points (not significant).
- **Retrieval is strong and close to saturated.** Hybrid retrieval beats BM25 by 6.4 nDCG@10
  (p < 0.001) but is indistinguishable from dense retrieval alone (+0.6, p = 0.352): the tuned
  fusion weight (α = 0.9) leaves BM25 with little influence. Reranking adds 2.4 nDCG@10
  (p = 0.008) and lifts Recall@1 from 75.7 to 78.5. End-to-end, the BM25-only and no-reranker
  ablations stay within the noise (Holm p = 0.155 and 1.0 on abstract label F1).
- **Ranking cutoff is the largest single error category.** 52 of the 152 errors are gold
  abstracts that were retrieved but not ranked first. Oracle abstracts raise abstract label F1 from
  57.5 to 71.9 (claim macro-F1 to 71.7), so retrieval alone does not cap performance: substantial
  headroom remains in rationale selection and verification. The verifier itself is conservative: given the gold rationale it
  separates SUPPORT from CONTRADICT 86.6% of the time (zero-shot NLI 74.6%, TF-IDF 60.8%) but
  reaches only 67.0% three-way accuracy, i.e. it often answers NEI even when the evidence is right
  there. The claim-level confusions confirm this: SUPPORT→NEI (26) and CONTRADICT→NEI (24) are
  the most frequent errors, and CONTRADICT is the hardest class (F1 57.9 vs 75.1 for SUPPORT).
- **Precision/recall trade-off of the decision rule.** Validation selected verifying only the
  top-1 abstract: at the selected threshold (0.3), validation abstract-label precision drops from
  71.8 with one verified abstract to 30.8 with five, while recall grows only from 56.5 to 64.8
  (F1 63.2 vs 41.8). On test this gives precision 65.6 / recall 51.2. With a single abstract per claim, all aggregation strategies coincide, so
  multi-abstract aggregation does not affect the tuned system.
- **What the errors say** (152 errors over 118 claims). The largest category is *ranking cutoff*
  (52, 34.2%): the gold abstract was retrieved but not ranked first (16 of them at rank 2; 23 belong
  to multi-abstract claims). Gold pairs of multi-abstract claims are missed 90.3% of the time vs
  41.6% (Fisher OR 13.1), but this is mostly by design: with one verified abstract per claim, 21 of
  the 31 gold pairs of the 10 multi-abstract test claims cannot be verified at all, so the gap
  reflects the decision rule more than claim difficulty. Next come spurious verdicts on claims
  without evidence (25), rationale misses (20), verdicts on a non-evidence abstract (16) and
  SUPPORT/CONTRADICT flips (15). Pairs whose rationale shares little vocabulary with the claim are
  missed more often (56.2% vs 40.2%, raw p = 0.026), but this does not survive Holm correction over
  the 10 phenomena tested (adjusted p = 0.24). Negation shows a higher miss rate (56.0% vs 47.8%)
  but on 25 pairs it is not significant (raw p = 0.524).
- **Variance and cost.** Three verifier seeds give abstract label F1 57.7 ± 1.4 and claim
  macro-F1 68.0 ± 0.3; the 95% bootstrap interval of the main system is about ±7 points, so the
  300-claim test set cannot resolve differences of 2-3 points. The full pipeline has 149.6 M
  parameters (571 MB fp32) and answers in 1.82 s per claim on CPU, 88% of it spent reranking 50
  candidates, and 0.72 s on the Apple M4 GPU (MPS).

## Demo

```bash
streamlit run app.py          # http://localhost:8501
```

- **Verify a claim:** free text or one of the example claims (test-set claims with their gold
  label, plus free-text claims). Shows the verdict, confidence, class probabilities,
  per-stage latency, the top-10 reranked abstracts, and every verified abstract with its
  rationale sentences highlighted (selector score as superscript) and its BM25, dense, fused,
  cross-encoder and final scores.
- **Batch file:** upload `.txt` (one claim per line), `.csv` (column `claim`) or `.jsonl`
  (field `claim`), up to 50 claims; download the verdicts as CSV.
- **Input checks:** empty, too short, too long (> 1,000 characters), non-text or non-UTF-8
  input gets a clear error message instead of a prediction.
- **English only:** the corpus and all models are English, so the app asks for English claims;
  other languages are not rejected but get unreliable verdicts.
- **System card (sidebar):** model per stage, parameter count, fp32 size, device, load time and
  fallback warnings. The held-out test scores from `artifacts/metrics.json` are shown only when
  the fine-tuned models and the full corpus are loaded; with any fallback or the offline sample
  the sidebar says that those scores do not describe the running session.

**Efficiency** (single-claim latency of the advanced system and model sizes):

<!-- BEGIN:efficiency -->
| stage (ms, mean) | cpu | mps |
| --- | ---: | ---: |
| retrieval | 14.5 | 7.5 |
| rerank | 1597.6 | 578.3 |
| rationale | 150.9 | 79.8 |
| verification | 61.6 | 49.9 |
| aggregation | 0.2 | 0.1 |
| total | 1824.8 | 715.7 |

30 test claims, one at a time, after 3 warm-up claims.

| stage | model | parameters | fp32 weights |
| --- | --- | ---: | ---: |
| dense | `BAAI/bge-small-en-v1.5` | 33.4 M | 127.3 MB |
| reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | 22.7 M | 86.6 MB |
| rationale | `artifacts/models/rationale_selector` | 22.7 M | 86.6 MB |
| verifier | `artifacts/models/verifier` | 70.8 M | 270.2 MB |

Total: 149.6 M parameters, 571 MB of fp32 weights.
<!-- END:efficiency -->

## Docker

```bash
docker build -t nlp-project .
docker run -p 8501:8501 nlp-project      # then open http://localhost:8501
```

The image is CPU-only (PyTorch CPU wheels). At build time it downloads and preprocesses
SciFact, caches the pretrained models and builds the dense index, so the container runs
offline as a non-root user with a health check. Fine-tuned weights in `artifacts/models/` are
copied into the image when present; otherwise the build downloads them from the GitHub release
(`make weights`), and if that also fails the demo uses the zero-shot fallbacks and says so in
the sidebar. In that case the build also retrains the TF-IDF verifier from
`configs/baseline.yaml`, whose BM25 now uses the tuned b = 0.9, so it can pick a different
regularisation strength than the evaluated baseline (trained with b = 0.75).

Verified from a fresh clone of this repository on Apple M4 (Docker 29, linux/arm64; the CPU wheels
also exist for x86_64): `docker build --no-cache` took 16.5 minutes (4 installing dependencies,
3 downloading the release weights, 7 building the dense index; log in
`artifacts/logs/docker_build.log`) and yields a 3.67 GB image (`docker image ls`). The demo loads
the fine-tuned selector and verifier and shows the held-out test scores, the health check passes,
the container runs as an unprivileged user, and it works without network access:

```bash
docker run --rm --network none nlp-project \
  python -m src.inference --claim "Autophagy declines in aged organisms."
```

## Project Structure

```
nlp-project/
├── app.py                     # Streamlit demo
├── train.py                   # training entry point (python train.py --config ...)
├── configs/
│   ├── baseline.yaml          # lexical baseline
│   └── config.yaml            # advanced system (tuned values)
├── data/
│   ├── raw/                   # downloaded SciFact release (git-ignored)
│   ├── processed/             # normalised corpus + fit/val/test splits (git-ignored)
│   ├── sample/                # deterministic offline subset
│   └── scripts/               # download_scifact.py, download_models.py, make_sample.py, weights.py
├── models/
│   ├── baseline.py            # BM25, TF-IDF sentence scorer, TF-IDF verifier, LSA encoder
│   ├── advanced.py            # dense/hybrid retrieval, cross-encoders, rationale, NLI, aggregation
│   └── utils.py               # seeding, devices, timing, score maths, fallbacks
├── src/
│   ├── preprocessing.py       # schema validation, normalisation, grouped split
│   ├── training.py            # fine-tuning loop, sweeps, TF-IDF training
│   ├── training_data.py       # training-example construction
│   ├── evaluation.py          # SciFact, claim-level and retrieval metrics
│   ├── significance.py        # paired bootstrap, McNemar, Holm
│   ├── inference.py           # pipeline, input validation, CLI
│   ├── components.py          # config -> components with fallbacks
│   ├── tuning.py              # validation-only tuning
│   ├── experiments.py         # baselines, ablations, oracles, seeds -> metrics.json
│   ├── benchmark.py           # latency and model sizes
│   ├── error_analysis.py      # error taxonomy and tags
│   ├── reporting.py, figures.py, readme_tables.py   # report/README assets
│   ├── display.py             # demo presentation helpers
│   └── config.py              # typed YAML configuration
├── notebooks/
│   ├── exploration.ipynb      # dataset analysis
│   └── analysis.ipynb         # results and error analysis
├── tests/                     # offline unit tests (pytest -q)
├── artifacts/                 # metrics.json, predictions/, error_analysis.*, training/ logs
├── report/                    # main.tex, references.bib, generated tables/ and figures/
├── report.pdf
├── Dockerfile
├── Makefile
├── requirements.txt
└── README.md
```

**Tests.** `pytest -q` runs the offline suite (91 tests): preprocessing and schema validation,
BM25 and fusion, transformer forward passes on a tiny locally built BERT, rationale selection,
NLI label mapping, aggregation, the official metrics against hand-computed values,
bootstrap/McNemar/Holm, the end-to-end pipeline on fallbacks, tuning, error taxonomy, upload
parsing (malformed CSV and deeply nested JSONL), the release-weights archive (reproducible
packaging, checksum mismatch, unsafe members, clean fallback without a URL) and the Streamlit
app (via `streamlit.testing`), including the hidden test scores under fallbacks.

## Future Work

- **Verify more than one abstract without losing precision:** calibrate abstract-level
  confidences (temperature scaling on validation) or learn the decision with a claim-level
  classifier over the top-k verdicts, so multi-abstract claims stop being capped at one abstract.
- **Stronger and joint verification:** larger verifiers (DeBERTa-v3-base/large, or the
  long-context, weakly-supervised MultiVerS approach) and joint rationale+label training; training
  on additional NLI/fact-checking data (FEVER, VitaminC) to reduce the NEI over-prediction.
- **Cheaper reranking:** rerank 20 instead of 50 candidates (validation nDCG@10 is in
  `artifacts/metrics.json → tuning.reranker`), distil or quantise the cross-encoder, and cache
  corpus-side computation for CPU serving.
- **Robustness:** targeted tests for negation, numerical and directional claims (contrastive
  evidence in the spirit of VitaminC), and evaluation on Climate-FEVER / HoVer for transfer and
  multi-hop claims.
- **Statistical power:** evaluate on the official SciFact test leaderboard and run k-fold
  cross-validation on train to narrow the confidence intervals.

## Use of AI tools

I directed the project scope, architecture, experiment design, and rubric checks, and used AI tools for research support, drafting/phrasing, code reviews, and implementation assistance under my supervision.

My own contribution: Problem framing, selecting the SciFact verification setup, defining the evaluation and error-analysis criteria, reviewing all generated diffs and metrics, writing and revising the report prose, and verifying final submission readiness.

## References

- Wadden et al. (2020). *Fact or Fiction: Verifying Scientific Claims.* EMNLP.
- Wadden et al. (2022). *MultiVerS: Improving scientific claim verification with weak supervision
  and full-document context.* Findings of NAACL.
- Thorne et al. (2018). *FEVER: a Large-scale Dataset for Fact Extraction and VERification.* NAACL.
- Robertson & Zaragoza (2009). *The Probabilistic Relevance Framework: BM25 and Beyond.* FnTIR.
- Karpukhin et al. (2020). *Dense Passage Retrieval for Open-Domain Question Answering.* EMNLP.
- Reimers & Gurevych (2019). *Sentence-BERT.* EMNLP-IJCNLP.
- Xiao et al. (2024). *C-Pack: Packed Resources For General Chinese Embeddings* (BGE models). arXiv:2309.07597v5; SIGIR 2024.
- Cormack, Clarke & Büttcher (2009). *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods.* SIGIR.
- Nogueira & Cho (2019). *Passage Re-ranking with BERT.* arXiv:1901.04085.
- Nguyen et al. (2016). *MS MARCO: A Human Generated MAchine Reading COmprehension Dataset.* CoCo@NIPS.
- Wang et al. (2020). *MiniLM: Deep Self-Attention Distillation for Task-Agnostic Compression of Pre-Trained Transformers.* NeurIPS.
- He, Gao & Chen (2023). *DeBERTaV3.* ICLR.
- Williams, Nangia & Bowman (2018). *A Broad-Coverage Challenge Corpus for Sentence Understanding through Inference.* NAACL.
- Thakur et al. (2021). *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS Datasets and Benchmarks.
- Koehn (2004). *Statistical Significance Tests for Machine Translation Evaluation.* EMNLP.
- Dietterich (1998). *Approximate Statistical Tests for Comparing Supervised Classification Learning Algorithms.* Neural Computation.
- Holm (1979). *A Simple Sequentially Rejective Multiple Test Procedure.* Scandinavian Journal of Statistics.

The full bibliography is in `report/references.bib`.
