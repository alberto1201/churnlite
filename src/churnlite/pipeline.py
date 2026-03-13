"""
pipeline.py — ChurnPipeline class for ChurnLite.

This module defines ChurnPipeline, which orchestrates the full workflow:
  load data → split → train model → predict → (optionally) save results.

This is an example of *Composition*: ChurnPipeline contains a ChurnModel instance.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Union, Optional, Any

import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

# Relative imports from the same package
from .io import load_csv, save_csv, split_xy
from .model import ChurnModel

# Type alias for paths
PathLike = Union[str, Path]


# --- Composition ---
# ChurnPipeline HAS-A ChurnModel (composition).
# The pipeline delegates training/prediction to the model.
@dataclass
class ChurnPipeline:
    """
    Full churn prediction workflow.

    This class coordinates:
      1. Loading data (CSV or DataFrame)
      2. Splitting into train and test sets
      3. Training a ChurnModel
      4. Generating predictions and metrics
      5. Saving predictions to CSV

    Attributes
    ----------
    model : ChurnModel
        The underlying model. Created automatically if not provided.
        This is an example of *composition* (ChurnPipeline contains a ChurnModel).
    last_run_time : datetime or None
        Timestamp of the last run() call. None until run() is called.

    Example
    -------
    >>> pipe = ChurnPipeline()
    >>> result = pipe.run("churn.csv")
    >>> print(result["metrics"])
    """

    # Composition: ChurnPipeline contains a ChurnModel instance
    model: ChurnModel = field(default_factory=ChurnModel)

    # Instance attribute: tracks when the pipeline last ran
    last_run_time: Optional[datetime] = field(default=None)

    # --- Magic method ---
    def __repr__(self) -> str:
        """Return a readable string representation of the pipeline."""
        when = (
            self.last_run_time.isoformat(timespec="seconds")
            if self.last_run_time
            else "never"
        )
        return f"ChurnPipeline(last_run_time={when}, model={self.model})"

    def run(
        self,
        data: Union[PathLike, pd.DataFrame],
        *,
        id_col: str = "id",           # keyword argument with default
        target_col: str = "churn",    # keyword argument with default
        test_size: float = 0.2,       # default argument: 20% for testing
        random_state: int = 42,       # default argument: for reproducibility
    ) -> dict[str, Any]:
        """
        Run the full pipeline: load → train → predict → return results.

        Parameters
        ----------
        data : str, Path, or pd.DataFrame
            Path to a CSV file, or a DataFrame already loaded in memory.
        id_col : str, optional
            Name of the ID column. Default "id".
        target_col : str, optional
            Name of the target column. Default "churn".
        test_size : float, optional
            Fraction of data to use for testing. Default 0.2 (20%).
        random_state : int, optional
            Random seed for reproducibility. Default 42.

        Returns
        -------
        dict with keys:
            - "predictions" : pd.DataFrame
            - "metrics"     : dict (empty if no target column in data)
            - "model"       : ChurnModel
        """
        # --- Functions: pass by reference ---
        # DataFrames are passed by reference in Python.
        # We use .copy() to avoid modifying the caller's data.
        if isinstance(data, pd.DataFrame):
            df = data.copy()
        else:
            # load_csv returns a new DataFrame from disk
            df = load_csv(data)

        # Split into X (features), y (target), and ids
        X, y, ids = split_xy(df, id_col=id_col, target_col=target_col)

        # --- Prediction-only mode (no target column in the data) ---
        if y is None:
            # Model must already be trained
            proba = self.model.predict_proba(X)
            preds = pd.DataFrame({
                id_col: ids,
                "churn_probability": proba,
            })
            self.last_run_time = datetime.now()
            return {"predictions": preds, "metrics": {}, "model": self.model}

        # --- Training mode ---
        # Split into train and test sets
        X_train, X_test, y_train, y_test, ids_train, ids_test = train_test_split(
            X, y, ids,
            test_size=test_size,
            random_state=random_state,
            stratify=y,  # keep the same churn ratio in both sets
        )

        # Train the model
        self.model.fit(X_train, y_train)

        # Predict probabilities on the test set
        proba = self.model.predict_proba(X_test)
        labels = (proba >= self.model.threshold).astype(int)

        # Build a neat predictions DataFrame
        preds = pd.DataFrame({
            id_col: ids_test.values,
            "churn_probability": proba,
            "prediction": labels,
            target_col: y_test.values,
        })

        # Calculate ROC-AUC (how well the model separates churners from non-churners)
        metrics = {
            "roc_auc": round(float(roc_auc_score(y_test, proba)), 4)
        }

        # Record when this run finished
        self.last_run_time = datetime.now()

        return {
            "predictions": preds,
            "metrics": metrics,
            "model": self.model,
        }

    def save_predictions(
        self,
        predictions_df: pd.DataFrame,
        output_path: PathLike,
    ) -> Path:
        """
        Save the predictions DataFrame to a CSV file.

        Parameters
        ----------
        predictions_df : pd.DataFrame
            The predictions returned by run().
        output_path : str or Path
            Where to save the CSV.

        Returns
        -------
        Path
            The path where the file was saved.
        """
        return save_csv(predictions_df, output_path)
