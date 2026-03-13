"""
io.py — Input/Output utilities for ChurnLite.

This module handles loading and saving data files,
and splitting a DataFrame into features (X), target (y) and IDs.
"""

from __future__ import annotations

# --- Paths ---
# pathlib.Path makes it easy to work with file paths on any OS.
from pathlib import Path

# Union lets us say "this argument can be a str OR a Path"
# Optional lets us say "this can be None"
from typing import Union, Optional

import pandas as pd

# PathLike is our own type alias: either a string or a Path object.
# This is an example of how we handle *paths* in a clean way.
PathLike = Union[str, Path]


def load_csv(path: PathLike) -> pd.DataFrame:
    """
    Load a CSV file from disk into a pandas DataFrame.

    Parameters
    ----------
    path : str or Path
        Location of the CSV file.

    Returns
    -------
    pd.DataFrame
        The loaded data.

    Example
    -------
    >>> df = load_csv("data/churn.csv")
    """
    # Path(path) converts a string to a Path object if needed
    return pd.read_csv(Path(path))


def save_csv(df: pd.DataFrame, path: PathLike) -> Path:
    """
    Save a DataFrame to a CSV file on disk.

    Creates any missing parent folders automatically.

    Parameters
    ----------
    df : pd.DataFrame
        The data to save.
    path : str or Path
        Where to save the CSV.

    Returns
    -------
    Path
        The path where the file was saved.

    Example
    -------
    >>> saved_path = save_csv(predictions_df, "outputs/predictions.csv")
    """
    out = Path(path)
    # mkdir creates the folder if it does not exist yet
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return out


def split_xy(
    df: pd.DataFrame,
    *,                          # everything after * must be passed as keyword arg
    id_col: str = "id",         # default argument: column name for IDs
    target_col: str = "churn",  # default argument: column name for target
) -> tuple[pd.DataFrame, Optional[pd.Series], pd.Series]:
    """
    Split a DataFrame into:
      - X : feature columns (no id, no target)
      - y : target column (or None if not present)
      - ids : the id column (kept for output, not for training)

    Parameters
    ----------
    df : pd.DataFrame
        Full dataset.
    id_col : str, optional
        Name of the ID column. Default is "id".
    target_col : str, optional
        Name of the target column. Default is "churn".

    Returns
    -------
    tuple of (X, y, ids)

    Example
    -------
    >>> X, y, ids = split_xy(df, id_col="id", target_col="churn")
    """
    # Keep IDs separate (not a feature, not the target)
    ids = df[id_col]

    # Build the list of columns to drop from features
    cols_to_drop = [id_col]
    if target_col in df.columns:
        cols_to_drop.append(target_col)

    X = df.drop(columns=cols_to_drop)
    y = df[target_col] if target_col in df.columns else None

    return X, y, ids
