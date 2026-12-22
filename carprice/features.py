"""Fitted feature steps. Anything that learns from data lives here so it can sit inside the Pipeline."""
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from carprice.cleaning import FEATURE_SEP


def flag_name(feature):
    return "Has_" + re.sub(r"\W+", "_", feature).strip("_")


class VariantTokens(BaseEstimator, TransformerMixin):
    """Binary flags for the most common words of the free-text variant ('VTi Oriel 1.8 i-VTEC' -> vti, oriel, ...).
    The word list is learned in fit(), so it comes from the training fold only."""

    def __init__(self, top_k=60, min_count=30):
        self.top_k = top_k
        self.min_count = min_count

    @staticmethod
    def _words(text):
        return set(re.findall(r"[a-z0-9][a-z0-9.+\-]*", str(text).lower())) if isinstance(text, str) else set()

    def _rows(self, X):
        col = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
        return [self._words(t) for t in col]

    def fit(self, X, y=None):
        counts = Counter()
        for words in self._rows(X):
            counts.update(words)
        ranked = sorted(((k, c) for k, c in counts.items() if c >= self.min_count), key=lambda kv: (-kv[1], kv[0]))
        self.vocab_ = [k for k, _ in ranked[: self.top_k]]
        return self

    def transform(self, X):
        rows = self._rows(X)
        out = np.array([[int(w in r) for w in self.vocab_] for r in rows], dtype=float)
        return out.reshape(len(rows), len(self.vocab_))

    def get_feature_names_out(self, input_features=None):
        return np.array(["Var_" + w for w in self.vocab_])


class EquipmentFlags(BaseEstimator, TransformerMixin):
    """Binary flags for the `top_k` most common equipment items.

    The item list (vocab_) is learned in fit(), so it comes from the training fold only.
    In BASELINE_V1 this list was computed on the full dataset before the split.
    """

    def __init__(self, top_k=10, sep=FEATURE_SEP):
        self.top_k = top_k
        self.sep = sep

    def _items(self, X):
        col = X.iloc[:, 0] if isinstance(X, pd.DataFrame) else pd.Series(np.asarray(X).ravel())
        return [set(s.split(self.sep)) if isinstance(s, str) and s else set() for s in col]

    def fit(self, X, y=None):
        counts = Counter()
        for items in self._items(X):
            counts.update(items)
        ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))   # deterministic ties
        self.vocab_ = [k for k, _ in ranked[: self.top_k]]
        return self

    def transform(self, X):
        rows = self._items(X)
        out = np.array([[int(f in items) for f in self.vocab_] for items in rows], dtype=float)
        return out.reshape(len(rows), len(self.vocab_))

    def get_feature_names_out(self, input_features=None):
        return np.array([flag_name(f) for f in self.vocab_])
