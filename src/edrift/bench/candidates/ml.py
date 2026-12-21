"""C2: gradient-boosted trees on the tools' measures, trained on the train split.

scikit-learn's HistGradientBoostingClassifier: histogram-based gradient boosting, the algorithm family of LightGBM
(the plan named LightGBM; its macOS wheel needs a system OpenMP library this project does not install). Missing
measures are handled natively. Small trees and a fixed seed: 300 training cases do not support more.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from edrift.bench.answer import Answer, Hypothesis
from edrift.bench.features import NAMES

SEED = 20261221


def train(features: pd.DataFrame, labels: pd.Series) -> HistGradientBoostingClassifier:
    model = HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.05, max_depth=3, min_samples_leaf=5, l2_regularization=1.0, random_state=SEED
    )
    return model.fit(features[list(NAMES)], labels)


def answers(model: HistGradientBoostingClassifier, features: pd.DataFrame) -> list[Answer]:
    proba = np.asarray(model.predict_proba(features[list(NAMES)]))
    return ranked_answers(features["case_id"], proba, [str(c) for c in np.asarray(model.classes_)])


def ranked_answers(case_ids: Iterable[str], proba: np.ndarray, classes: list[str]) -> list[Answer]:
    """Refuse when that is the most likely class, otherwise the three most likely causes with their probability."""
    out = []
    for case_id, p in zip(case_ids, proba, strict=True):
        order = np.argsort(-p)
        if classes[order[0]] == "refuse":
            out.append(Answer(case_id=case_id, status="refuse"))
            continue
        ranked = [k for k in order if classes[k] != "refuse"][:3]
        hypotheses = [Hypothesis(cause=classes[k], confidence=round(float(p[k]), 3)) for k in ranked]
        out.append(Answer(case_id=case_id, status="diagnosis", hypotheses=hypotheses))
    return out
