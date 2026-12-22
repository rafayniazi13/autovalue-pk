import numpy as np
import pytest

from carprice.conformal import ConformalIntervals, conformal_quantile, coverage_report


def test_quantile_is_finite_sample_corrected():
    s = np.arange(1, 10)                      # n=9, alpha=0.2 -> ceil(10*0.8)=8 -> 8th smallest
    assert conformal_quantile(s, 0.2) == 8
    assert conformal_quantile(s, 0.01) == 9   # capped at the largest score


@pytest.mark.parametrize("mode", ["global", "mondrian"])
def test_coverage_close_to_nominal_on_exchangeable_data(mode):
    rng = np.random.default_rng(1)
    n = 20000
    truth = rng.uniform(5e5, 2e7, n)
    pred = truth * np.exp(rng.normal(0, 0.15, n))       # multiplicative noise, independent of price
    cal, test = slice(0, 10000), slice(10000, None)
    ci = ConformalIntervals(0.2, mode).fit(pred[cal], truth[cal])
    lo, hi = ci.predict_interval(pred[test])
    cov = coverage_report(truth[test], lo, hi)["coverage"]
    assert 0.77 < cov < 0.83


def test_interval_contains_prediction_and_is_ordered():
    ci = ConformalIntervals(0.2).fit([1e6, 2e6, 3e6, 4e6], [1.1e6, 1.8e6, 3.3e6, 3.9e6])
    lo, hi = ci.predict_interval(np.array([1e6, 5e6]))
    assert (lo < np.array([1e6, 5e6])).all() and (hi > np.array([1e6, 5e6])).all()
