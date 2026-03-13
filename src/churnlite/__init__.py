"""
ChurnLite — A simple churn prediction library.

This package provides two main classes:
  - ChurnModel   : trains a Logistic Regression model and returns predictions.
  - ChurnPipeline: runs the full workflow (load → train → predict → save).

Quick start
-----------
>>> from churnlite import ChurnPipeline
>>> pipe = ChurnPipeline()
>>> result = pipe.run("churn.csv")
>>> print(result["metrics"])
"""

from .model import ChurnModel
from .pipeline import ChurnPipeline

# __all__ controls what gets exported when someone does: from churnlite import *
__all__ = ["ChurnModel", "ChurnPipeline"]

__version__ = "0.1.0"
