"""
tests/test_churnlite.py — Basic tests for the ChurnLite library.

Run with:   pytest tests/
"""

import pandas as pd
import numpy as np
import pytest

# We import from the src folder (pytest finds it automatically with pyproject.toml)
from churnlite import ChurnModel, ChurnPipeline


# ── Helper: create a tiny fake dataset ──────────────────────────────────────

def make_fake_df(n: int = 100) -> pd.DataFrame:
    """Return a small DataFrame with the correct column names."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "id":            range(1, n + 1),
        "longdist":      rng.uniform(0, 100, n),
        "internat":      rng.uniform(0, 20, n),
        "local":         rng.uniform(0, 200, n),
        "int_disc":      rng.integers(0, 2, n),
        "billtype":      rng.integers(0, 2, n),
        "age":           rng.integers(18, 75, n),
        "gender":        rng.integers(0, 2, n),
        "marital":       rng.integers(0, 2, n),
        "children":      rng.integers(0, 5, n),
        "est_inco":      rng.uniform(15000, 100000, n),
        "car":           rng.integers(0, 2, n),
        "pay_Bank":      rng.integers(0, 2, n),
        "pay_CreditCard":rng.integers(0, 2, n),
        "pay_Cash":      rng.integers(0, 2, n),
        "churn":         rng.integers(0, 2, n),
    })


# ── Tests ────────────────────────────────────────────────────────────────────

def test_churn_model_default_threshold():
    """ChurnModel.DEFAULT_THRESHOLD should be 0.5."""
    assert ChurnModel.DEFAULT_THRESHOLD == 0.5


def test_churn_model_repr_untrained():
    """An untrained model should say 'untrained' in its repr."""
    m = ChurnModel()
    assert "untrained" in repr(m)


def test_churn_model_fit_and_predict():
    """fit() should train the model; predict_proba() should return valid probabilities."""
    df = make_fake_df(200)
    X = df.drop(columns=["id", "churn"])
    y = df["churn"]

    m = ChurnModel()
    m.fit(X, y)

    assert m.model is not None
    assert m.trained_at is not None
    assert "trained" in repr(m)

    proba = m.predict_proba(X)
    assert len(proba) == len(X)
    assert proba.min() >= 0.0
    assert proba.max() <= 1.0


def test_churn_model_predict_labels():
    """predict() should return only 0s and 1s."""
    df = make_fake_df(200)
    X = df.drop(columns=["id", "churn"])
    y = df["churn"]

    m = ChurnModel()
    m.fit(X, y)
    labels = m.predict(X)

    assert set(labels).issubset({0, 1})


def test_churn_model_raises_before_fit():
    """predict_proba() should raise ValueError if called before fit()."""
    m = ChurnModel()
    df = make_fake_df(10)
    X = df.drop(columns=["id", "churn"])
    with pytest.raises(ValueError):
        m.predict_proba(X)


def test_pipeline_run_returns_keys():
    """run() should return a dict with 'predictions', 'metrics', and 'model'."""
    df = make_fake_df(200)
    pipe = ChurnPipeline()
    result = pipe.run(df)

    assert "predictions" in result
    assert "metrics" in result
    assert "model" in result


def test_pipeline_metrics_contain_roc_auc():
    """run() with a labeled dataset should compute roc_auc."""
    df = make_fake_df(200)
    pipe = ChurnPipeline()
    result = pipe.run(df)

    assert "roc_auc" in result["metrics"]
    auc = result["metrics"]["roc_auc"]
    assert 0.0 <= auc <= 1.0


def test_pipeline_predictions_columns():
    """Predictions DataFrame should contain the expected columns."""
    df = make_fake_df(200)
    pipe = ChurnPipeline()
    result = pipe.run(df)
    preds = result["predictions"]

    for col in ["id", "churn_probability", "prediction", "churn"]:
        assert col in preds.columns


def test_pipeline_repr():
    """Pipeline repr should mention last_run_time."""
    pipe = ChurnPipeline()
    assert "ChurnPipeline" in repr(pipe)
