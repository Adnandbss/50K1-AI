"""C2T: the strongest baseline without a language model, reading the meter data and the documents.

It answers the obvious question "what if a classifier saw the text too?": an agent that only beats C2 (data) and C0
(documents) separately has not shown it combines them better than a plain classifier does (criteria, addendum 3).

C2T is a product of experts: C2's probabilities (the same trees, trained on train) times those of a multinomial naive
Bayes on the documents' words, p(cause) ~ p_C2(cause) x p_NB(cause)^w, with w = 1 fixed by rule, not tuned.

The text model needs more than one phrasing set. Each split has its own sentence frames, so a naive Bayes fitted on
train alone is at chance on dev (14 % top-1), while fitted on train and dev it reads the test documents (47 % top-1
in `tools/audit_bench.py`). For the test run, as pre-registered in addendum 3, it is fitted on train and dev; on dev,
only the train-only variant can be scored, and it says nothing about the text's value. A stacked design (trees over
out-of-fold text probabilities) was dropped: within train the text looks reliable through shared frames, and the
trees learned to over-trust it (42 % top-1 on dev against 67 % for C2).
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from edrift.analysis.context import Document
from edrift.bench.answer import Answer
from edrift.bench.candidates import ml
from edrift.bench.features import NAMES

TEXT_WEIGHT = 1.0


def document_words(documents: Sequence[Document]) -> list[str]:
    return [w for doc in documents for w in re.findall(r"[a-z]+", doc.text.lower())]


class NaiveBayes[Item]:
    """Multinomial naive Bayes with add-one smoothing, over any items and token function."""

    def __init__(self, tokens: Callable[[Item], list[str]]) -> None:
        self.tokens = tokens
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.prior: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, items: Sequence[Item], labels: Sequence[str]) -> NaiveBayes[Item]:
        for item, label in zip(items, labels, strict=True):
            found = self.tokens(item)
            self.prior[label] += 1
            self.counts[label].update(found)
            self.vocabulary.update(found)
        return self

    @property
    def classes(self) -> list[str]:
        return sorted(self.prior)

    def log_posterior(self, item: Item) -> dict[str, float]:
        seen = [t for t in self.tokens(item) if t in self.vocabulary]
        total_prior = sum(self.prior.values())
        out = {}
        for label in self.classes:
            denominator = sum(self.counts[label].values()) + len(self.vocabulary)
            out[label] = math.log(self.prior[label] / total_prior) + sum(
                math.log((self.counts[label][t] + 1) / denominator) for t in seen
            )
        return out

    def probabilities(self, item: Item) -> dict[str, float]:
        logs = self.log_posterior(item)
        top = max(logs.values())
        weights = {c: math.exp(v - top) for c, v in logs.items()}
        total = sum(weights.values())
        return {c: w / total for c, w in weights.items()}

    def predict(self, item: Item) -> str:
        logs = self.log_posterior(item)
        return max(logs, key=lambda c: logs[c])


class FusedModel:
    def __init__(self, trees: HistGradientBoostingClassifier, text: NaiveBayes[Sequence[Document]], weight: float):
        self.trees, self.text, self.weight = trees, text, weight


def train(
    trees: HistGradientBoostingClassifier,
    documents: Sequence[Sequence[Document]],
    labels: Sequence[str],
    weight: float = TEXT_WEIGHT,
) -> FusedModel:
    """trees: C2's fitted model. documents and labels: the cases the text model learns from (traps left out)."""
    return FusedModel(trees, NaiveBayes(document_words).fit(documents, labels), weight)


def answers(model: FusedModel, features: pd.DataFrame, documents: Mapping[str, Sequence[Document]]) -> list[Answer]:
    """features: tool measures, one row per case; documents: each case's documents, by case id (nothing else)."""
    proba = np.asarray(model.trees.predict_proba(features[list(NAMES)]))
    classes = [str(c) for c in np.asarray(model.trees.classes_)]
    fused = []
    for case_id, p in zip(features["case_id"], proba, strict=True):
        text = model.text.probabilities(documents[case_id])
        q = np.array(
            [p[k] * (text.get(c, 1.0) ** model.weight if c != "refuse" else 1.0) for k, c in enumerate(classes)]
        )
        fused.append(q / q.sum())
    return ml.ranked_answers(features["case_id"], np.array(fused), classes)
