"""
model.py — ChurnModel class for ChurnLite.

This module defines the ChurnModel class, which wraps a scikit-learn
Logistic Regression pipeline and exposes a clean fit/predict interface.
"""

from __future__ import annotations

# dataclass automatically creates __init__ for us based on the fields we declare
from dataclasses import dataclass, field

# datetime is used to record when the model was trained
from datetime import datetime

from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --- Classes ---
# @dataclass is a decorator that generates __init__, __repr__, __eq__ automatically.
# We override __repr__ manually for a nicer output.
@dataclass
class ChurnModel:
    """
    A churn prediction model based on Logistic Regression.

    This class handles:
      - Preprocessing (scaling continuous features)
      - Training the model with fit()
      - Returning probabilities with predict_proba()
      - Returning 0/1 labels with predict()

    Attributes
    ----------
    DEFAULT_THRESHOLD : float
        Class attribute. Default decision threshold (0.5).
    threshold : float
        Instance attribute. Probability cutoff to classify as churn (1).
    model : Pipeline or None
        The trained scikit-learn pipeline. None until fit() is called.
    trained_at : datetime or None
        Timestamp of when the model was last trained. None until fit() is called.

    Example
    -------
    >>> m = ChurnModel()
    >>> m.fit(X_train, y_train)
    >>> proba = m.predict_proba(X_test)
    """

    # --- Class attribute ---
    # Shared by ALL instances of ChurnModel.
    # You can access it as ChurnModel.DEFAULT_THRESHOLD
    DEFAULT_THRESHOLD: float = 0.5

    # --- Instance attributes ---
    # Each instance gets its own copy of these.
    threshold: float = field(default=DEFAULT_THRESHOLD)
    model: Optional[Pipeline] = field(default=None)
    trained_at: Optional[datetime] = field(default=None)

    # --- Magic method ---
    # __repr__ controls what you see when you print() the object
    def __repr__(self) -> str:
        """Return a readable string representation of the model."""
        status = "trained" if self.model is not None else "untrained"
        when = (
            self.trained_at.isoformat(timespec="seconds")
            if self.trained_at
            else "not yet"
        )
        return (
            f"ChurnModel("
            f"status={status}, "
            f"threshold={self.threshold}, "
            f"trained_at={when})"
        )

    # --- Mutable attribute example ---
    # self.model starts as None (immutable default) but gets replaced
    # with a fitted Pipeline (mutable object) when fit() is called.

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "ChurnModel":
        """
        Train the model on features X and target y.

        Continuous columns are standardised (z-score).
        Binary/integer columns are passed through unchanged.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix (no id, no target column).
        y : pd.Series
            Target column. 1 = churn, 0 = no churn.

        Returns
        -------
        ChurnModel
            Returns self so you can chain calls: model.fit(X, y).predict_proba(X)
        """
        # Columns that need scaling (continuous numeric values)
        continuous_cols = ["longdist", "internat", "local", "age", "children", "est_inco"]
        # Only keep the ones that actually exist in X
        continuous_cols = [c for c in continuous_cols if c in X.columns]

        # All other columns go through unchanged (they are already 0/1 binary)
        passthrough_cols = [c for c in X.columns if c not in continuous_cols]

        # ColumnTransformer applies different transforms to different columns
        preprocessor = ColumnTransformer(
            transformers=[
                ("scale", StandardScaler(), continuous_cols),    # scale these
                ("pass", "passthrough", passthrough_cols),        # leave these alone
            ],
            remainder="drop",  # drop any column not listed above
        )

        # Pipeline chains preprocessing + model in one object
        self.model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("clf", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        )

        self.model.fit(X, y)

        # Record when training finished (uses datetime)
        self.trained_at = datetime.now()

        return self  # return self so we can chain methods

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return the churn probability for each row in X.

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        np.ndarray
            Array of floats between 0 and 1. Higher = more likely to churn.

        Raises
        ------
        ValueError
            If the model has not been trained yet.
        """
        if self.model is None:
            raise ValueError("Model is not trained yet. Call fit() first.")
        # predict_proba returns [[prob_class_0, prob_class_1], ...]
        # We only want the probability of class 1 (churn), so we take [:, 1]
        return self.model.predict_proba(X)[:, 1]

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return 0/1 churn labels using the model's threshold.

        Any customer with churn_probability >= threshold is predicted as churned (1).

        Parameters
        ----------
        X : pd.DataFrame
            Feature matrix.

        Returns
        -------
        np.ndarray
            Array of integers: 1 = predicted churn, 0 = predicted no churn.
        """
        proba = self.predict_proba(X)
        # Compare each probability to the threshold; convert True/False to int
        return (proba >= self.threshold).astype(int)
