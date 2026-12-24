"""Lexical models: BM25 retrieval, TF-IDF sentence scoring, TF-IDF verifier and LSA encoder.

These components need no pretrained weights. They form the lexical baseline
and double as offline fallbacks for the neural components in ``advanced.py``.
"""

from __future__ import annotations

import copy
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

import joblib
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import normalize

from src.preprocessing import LABELS, tokenize

NEGATION_CUES = frozenset(
    "not no never without lack lacks lacking fail fails failed absence absent neither nor "
    "unable cannot reduce reduces reduced decrease decreases decreased inhibit inhibits "
    "inhibited prevent prevents prevented".split()
)


class BM25Retriever:
    """Okapi BM25 over a fixed document collection, vectorised with sparse matrices.

    Uses the non-negative Lucene IDF ``log(1 + (N - df + 0.5) / (df + 0.5))``.
    Term statistics are computed once in :meth:`fit`; :meth:`set_params` only
    rebuilds the weight matrix, which makes grid search over ``k1``/``b`` cheap.
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        self.vocabulary: dict[str, int] = {}
        self._tf: sp.csr_matrix | None = None
        self._weights: sp.csc_matrix | None = None

    def fit(self, documents: Sequence[str]) -> BM25Retriever:
        """Index ``documents`` (one string per document)."""
        rows, cols, vals = [], [], []
        for row, text in enumerate(documents):
            for term, count in Counter(tokenize(text)).items():
                col = self.vocabulary.setdefault(term, len(self.vocabulary))
                rows.append(row)
                cols.append(col)
                vals.append(count)
        shape = (len(documents), len(self.vocabulary))
        self._tf = sp.csr_matrix((vals, (rows, cols)), shape=shape, dtype=np.float64)
        self._doc_len = np.asarray(self._tf.sum(axis=1)).ravel()
        self._avgdl = max(float(self._doc_len.mean()), 1e-9)
        df = np.bincount(self._tf.indices, minlength=shape[1])
        self._idf = np.log1p((shape[0] - df + 0.5) / (df + 0.5))
        self._build_weights()
        return self

    def set_params(self, k1: float, b: float) -> BM25Retriever:
        """Change ``k1``/``b`` without re-tokenising the collection."""
        self.k1, self.b = k1, b
        self._build_weights()
        return self

    def with_params(self, k1: float, b: float) -> BM25Retriever:
        """Return a copy with new ``k1``/``b`` that shares the fitted term statistics."""
        clone = copy.copy(self)
        return clone.set_params(k1, b)

    def _build_weights(self) -> None:
        if self._tf is None:
            raise RuntimeError("BM25Retriever.fit must be called before scoring")
        tf = self._tf.tocoo()
        norm = self.k1 * (1.0 - self.b + self.b * self._doc_len[tf.row] / self._avgdl)
        data = self._idf[tf.col] * tf.data * (self.k1 + 1.0) / (tf.data + norm)
        self._weights = sp.csc_matrix((data, (tf.row, tf.col)), shape=tf.shape)

    @property
    def n_documents(self) -> int:
        """Number of indexed documents."""
        return 0 if self._tf is None else self._tf.shape[0]

    def score(self, query: str) -> np.ndarray:
        """BM25 score of ``query`` against every document (zeros if no query term is known)."""
        if self._weights is None:
            raise RuntimeError("BM25Retriever.fit must be called before scoring")
        counts = Counter(self.vocabulary[t] for t in tokenize(query) if t in self.vocabulary)
        if not counts:
            return np.zeros(self.n_documents)
        cols = np.fromiter(counts.keys(), dtype=np.int64)
        qtf = np.fromiter(counts.values(), dtype=np.float64)
        return np.asarray(self._weights[:, cols] @ qtf).ravel()


class TfidfSentenceScorer:
    """Cosine similarity between a claim and candidate sentences in TF-IDF space."""

    def __init__(self, max_features: int = 50_000) -> None:
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            sublinear_tf=True,
            max_features=max_features,
        )

    def fit(self, texts: Sequence[str]) -> TfidfSentenceScorer:
        """Fit IDF statistics on a text collection (e.g. all corpus sentences)."""
        self.vectorizer.fit(texts)
        return self

    def score(self, claim: str, sentences: Sequence[str]) -> np.ndarray:
        """Similarity of ``claim`` to each sentence, in [0, 1]."""
        if not sentences:
            return np.zeros(0)
        matrix = self.vectorizer.transform([claim, *sentences])
        return np.asarray((matrix[1:] @ matrix[0].T).todense()).ravel()

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Cosine similarity for each (claim, sentence) pair, vectorised."""
        if not pairs:
            return np.zeros(0)
        claims = self.vectorizer.transform([c for c, _ in pairs])
        sentences = self.vectorizer.transform([s for _, s in pairs])
        return np.asarray(claims.multiply(sentences).sum(axis=1)).ravel()


def _pair_features(
    vectorizer: TfidfVectorizer, claims: Sequence[str], evidences: Sequence[str]
) -> sp.csr_matrix:
    """Feature matrix for (claim, evidence) pairs.

    Concatenates claim TF-IDF, evidence TF-IDF, their element-wise product
    (shared terms), and dense cues: cosine similarity, negation-cue counts and
    numeric-token overlap.
    """
    claim_m = vectorizer.transform(claims)
    evid_m = vectorizer.transform(evidences)
    overlap = claim_m.multiply(evid_m).tocsr()
    dense = []
    for claim, evidence, cos in zip(
        claims, evidences, np.asarray(overlap.sum(axis=1)).ravel(), strict=True
    ):
        c_tok, e_tok = tokenize(claim, False), tokenize(evidence, False)
        c_num = {t for t in c_tok if t[0].isdigit()}
        e_num = {t for t in e_tok if t[0].isdigit()}
        dense.append(
            [
                cos,
                sum(t in NEGATION_CUES for t in c_tok),
                sum(t in NEGATION_CUES for t in e_tok),
                len(c_num & e_num) / max(len(c_num), 1),
            ]
        )
    return sp.hstack([claim_m, evid_m, overlap, sp.csr_matrix(np.asarray(dense))]).tocsr()


class TfidfVerifier:
    """Multinomial logistic regression over TF-IDF pair features.

    ``predict_proba`` returns columns in :data:`src.preprocessing.LABELS` order
    (SUPPORT, CONTRADICT, NEI), matching the neural verifier interface.
    """

    labels: tuple[str, ...] = LABELS

    def __init__(self, C: float = 1.0, max_features: int = 50_000, seed: int = 42) -> None:  # noqa: N803
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize,
            lowercase=False,
            token_pattern=None,
            sublinear_tf=True,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=2,
        )
        self.model = LogisticRegression(
            C=C, max_iter=2000, class_weight="balanced", random_state=seed
        )

    def fit(
        self, claims: Sequence[str], evidences: Sequence[str], labels: Sequence[str]
    ) -> TfidfVerifier:
        """Fit the vectoriser and classifier on labelled (claim, evidence) pairs."""
        self.vectorizer.fit([*claims, *evidences])
        y = np.array([LABELS.index(label) for label in labels])
        self.model.fit(_pair_features(self.vectorizer, claims, evidences), y)
        return self

    def predict_proba(self, claims: Sequence[str], evidences: Sequence[str]) -> np.ndarray:
        """Class probabilities with shape ``(n, 3)``."""
        if not claims:
            return np.zeros((0, len(LABELS)))
        raw = self.model.predict_proba(_pair_features(self.vectorizer, claims, evidences))
        probs = np.zeros((len(claims), len(LABELS)))
        probs[:, self.model.classes_] = raw
        return probs

    def save(self, path: Path) -> None:
        """Serialise the fitted verifier with joblib."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> TfidfVerifier:
        """Load a verifier saved with :meth:`save`.

        joblib unpickles arbitrary objects, so only load files produced locally by
        ``src.training`` (``artifacts/models``), never files from untrusted sources.
        """
        model = joblib.load(path)
        if not isinstance(model, TfidfVerifier):
            raise TypeError(f"{path} does not contain a TfidfVerifier")
        return model


class LsaEncoder:
    """Offline dense encoder: TF-IDF followed by truncated SVD (latent semantic analysis).

    Mirrors the ``encode`` signature of ``sentence_transformers.SentenceTransformer``
    so :class:`models.advanced.DenseRetriever` can use it when no pretrained
    bi-encoder can be loaded.
    """

    def __init__(self, dim: int = 256, seed: int = 42) -> None:
        self.dim, self.seed = dim, seed
        self.vectorizer = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None, sublinear_tf=True
        )
        self.svd: TruncatedSVD | None = None

    def fit(self, texts: Sequence[str]) -> LsaEncoder:
        """Learn the TF-IDF vocabulary and SVD projection."""
        matrix = self.vectorizer.fit_transform(texts)
        dim = max(1, min(self.dim, matrix.shape[1] - 1, matrix.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=self.seed).fit(matrix)
        return self

    def encode(self, texts: Sequence[str], **_: object) -> np.ndarray:
        """L2-normalised embeddings, shape ``(len(texts), dim)``."""
        if self.svd is None:
            raise RuntimeError("LsaEncoder.fit must be called before encode")
        return normalize(self.svd.transform(self.vectorizer.transform(list(texts))))
