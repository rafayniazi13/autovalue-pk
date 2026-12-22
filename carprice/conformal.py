"""Split/cross conformal prediction intervals on the log scale.

Idea: collect honest errors |ln(1+y) - ln(1+prediction)| from out-of-fold predictions, take the
(1-alpha) quantile q, and report prediction * exp(+/- q). If new cars behave like the calibration cars,
about (1-alpha) of true prices fall inside. The error is relative, so expensive cars get wider PKR bands.
Mondrian variant: a separate q per bin of PREDICTED price, which fixes unequal coverage across segments.
"""
import numpy as np


def conformal_quantile(scores, alpha):
    """Finite-sample corrected quantile: the ceil((n+1)(1-alpha))-th smallest score."""
    s = np.sort(np.asarray(scores, float))
    k = min(int(np.ceil((len(s) + 1) * (1 - alpha))), len(s))
    return float(s[k - 1])


class ConformalIntervals:
    def __init__(self, alpha=0.2, mode="global", n_bins=3):
        self.alpha, self.mode, self.n_bins = alpha, mode, n_bins

    def fit(self, oof_pred, y):
        oof_pred, y = np.asarray(oof_pred, float), np.asarray(y, float)
        scores = np.abs(np.log1p(y) - np.log1p(np.clip(oof_pred, 0, None)))
        if self.mode == "global":
            self.edges_, self.q_ = np.array([]), [conformal_quantile(scores, self.alpha)]
        else:
            self.edges_ = np.quantile(oof_pred, np.linspace(0, 1, self.n_bins + 1)[1:-1])
            bins = np.digitize(oof_pred, self.edges_)
            self.q_ = [conformal_quantile(scores[bins == b], self.alpha) for b in range(self.n_bins)]
        return self

    def predict_interval(self, pred):
        pred = np.clip(np.asarray(pred, float), 0, None)
        q = np.array(self.q_)[np.digitize(pred, self.edges_)] if len(self.edges_) else self.q_[0]
        lp = np.log1p(pred)
        return np.expm1(lp - q), np.expm1(lp + q)

    @classmethod
    def from_dict(cls, d):
        obj = cls(d["alpha"], d["mode"], len(d["q_log"]))
        obj.edges_, obj.q_ = np.array(d["edges"], float), list(d["q_log"])
        return obj

    def to_dict(self):
        return {"alpha": self.alpha, "mode": self.mode, "edges": [float(e) for e in self.edges_],
                "q_log": [float(q) for q in self.q_]}


def coverage_report(y, lo, hi):
    y = np.asarray(y, float)
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))),
            "median_rel_width": float(np.median((hi - lo) / ((hi + lo) / 2)))}
