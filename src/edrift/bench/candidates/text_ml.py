"""C2T: the strongest baseline without a language model, reading the meter data and the documents.

It answers the obvious question "what if a classifier saw the text too?": an agent that only beats C2 (data) and C0
(documents) separately has not shown it combines them better than a plain classifier does (criteria, addendum 3).

C2T multiplies C2's probabilities by those of a multinomial naive Bayes on the documents' words, raised to a weight:
p(cause) ~ p_C2(cause) x p_NB(cause)^w. Two designs were measured on dev (docs/decisions.md, phase 2.5):
- stacking (trees on the measures plus out-of-fold text probabilities) scored 42 % top-1, against 67 % for C2: each
  split has its own phrasing, so the text model looks far more reliable on train (shared frames) than on new
  buildings, and the trees learned to over-trust it;
- fusion with a fixed weight learns nothing about how far to trust the text. Weights 0, 0.25, 0.5 and 1 gave 67 %,
  67 %, 63 % and 57 % top-1. C2T uses 0.25, the largest weight that does not lose accuracy on dev.
A classical text model does not carry over to phrasing it has not seen; that gap is what a language model may close.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from edrift.bench.answer import Answer
from edrift.bench.candidates import ml
from edrift.bench.cases import Case
from edrift.bench.features import NAMES

TEXT_WEIGHT = 0.25
Tokens = Callable[[Case], list[str]]


def words(case: Case) -> list[str]:
    return [w for entry in case.context for w in re.findall(r"[a-z]+", entry.text.lower())]


class NaiveBayes:
    """Multinomial naive Bayes with add-one smoothing, over any token function. Traps are not learned."""

    def __init__(self, tokens: Tokens = words) -> None:
        self.tokens = tokens
        self.counts: dict[str, Counter[str]] = defaultdict(Counter)
        self.prior: Counter[str] = Counter()
        self.vocabulary: set[str] = set()

    def fit(self, cases: Sequence[Case]) -> NaiveBayes:
        for case in cases:
            if case.kind == "trap":
                continue
            found = self.tokens(case)
            self.prior[case.expected] += 1
            self.counts[case.expected].update(found)
            self.vocabulary.update(found)
        return self

    @property
    def classes(self) -> list[str]:
        return sorted(self.prior)

    def log_posterior(self, case: Case) -> dict[str, float]:
        seen = [t for t in self.tokens(case) if t in self.vocabulary]
        total_prior = sum(self.prior.values())
        out = {}
        for cause in self.classes:
            denominator = sum(self.counts[cause].values()) + len(self.vocabulary)
            out[cause] = math.log(self.prior[cause] / total_prior) + sum(
                math.log((self.counts[cause][t] + 1) / denominator) for t in seen
            )
        return out

    def probabilities(self, case: Case) -> dict[str, float]:
        logs = self.log_posterior(case)
        top = max(logs.values())
        weights = {c: math.exp(v - top) for c, v in logs.items()}
        total = sum(weights.values())
        return {c: w / total for c, w in weights.items()}

    def predict(self, case: Case) -> str:
        logs = self.log_posterior(case)
        return max(logs, key=lambda c: logs[c])


class FusedModel:
    def __init__(self, trees: HistGradientBoostingClassifier, text: NaiveBayes, weight: float) -> None:
        self.trees, self.text, self.weight = trees, text, weight


def train(features: pd.DataFrame, cases: Sequence[Case], weight: float = TEXT_WEIGHT) -> FusedModel:
    """features: the tool measures of the training cases (one row per case, `case_id` column)."""
    labels = features["case_id"].map({c.case_id: c.expected for c in cases})
    return FusedModel(ml.train(features, labels), NaiveBayes().fit(cases), weight)


def answers(model: FusedModel, features: pd.DataFrame, cases: Sequence[Case]) -> list[Answer]:
    by_id = {c.case_id: c for c in cases}
    proba = np.asarray(model.trees.predict_proba(features[list(NAMES)]))
    classes = [str(c) for c in np.asarray(model.trees.classes_)]
    fused = []
    for case_id, p in zip(features["case_id"], proba, strict=True):
        text = model.text.probabilities(by_id[case_id])
        q = np.array(
            [p[k] * (text.get(c, 1.0) ** model.weight if c != "refuse" else 1.0) for k, c in enumerate(classes)]
        )
        fused.append(q / q.sum())
    return ml.ranked_answers(features["case_id"], np.array(fused), classes)
