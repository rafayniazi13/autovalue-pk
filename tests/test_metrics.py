import numpy as np
import pytest

from carprice.metrics import regression_metrics, segment_table


def test_perfect_prediction():
    y = np.array([1e6, 2e6, 3e6])
    m = regression_metrics(y, y)
    assert m["MAE"] == 0 and m["R2"] == 1 and m["Within10"] == 100 and m["RMSLE"] == 0


def test_known_values():
    y = np.array([100.0, 200.0])
    p = np.array([115.0, 180.0])
    m = regression_metrics(y, p)
    assert m["MAE"] == pytest.approx(17.5) and m["MSE"] == pytest.approx(312.5)
    assert m["MAPE"] == pytest.approx(12.5) and m["Within10"] == 50 and m["Within20"] == 100


def test_segment_table_counts():
    t = segment_table([1, 2, 3, 4], [1, 2, 3, 5], ["a", "a", "b", "b"])
    assert t.loc["a", "n"] == 2 and t.loc["b", "n"] == 2 and t.loc["a", "MAE"] == 0
