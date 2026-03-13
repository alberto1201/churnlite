# ChurnLite

A simple Python library to predict customer churn using Logistic Regression.

## Installation

```bash
pip install churnlite
```

Or install from TestPyPI:

```bash
pip install --index-url https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple churnlite
```

## What it does

ChurnLite takes a customer dataset (CSV or Excel), trains a Logistic Regression model,
and returns the probability that each customer will churn (stop using the service).

## Dataset format

Your CSV must have these columns:

| Column | Type | Description |
|--------|------|-------------|
| id | int | Customer identifier |
| longdist | float | Long-distance usage |
| internat | float | International usage |
| local | float | Local usage |
| int_disc | int (0/1) | Has discount |
| billtype | int (0/1) | Billing type |
| age | int | Customer age |
| gender | int (0/1) | Gender |
| marital | int (0/1) | Marital status |
| children | int | Number of children |
| est_inco | float | Estimated income |
| car | int (0/1) | Owns a car |
| pay_Bank | int (0/1) | Pays by bank transfer |
| pay_CreditCard | int (0/1) | Pays by credit card |
| pay_Cash | int (0/1) | Pays by cash |
| churn | int (0/1) | **Target**: 1 = churned, 0 = stayed |

## Quick start

```python
from churnlite import ChurnPipeline

# Run the full pipeline on your CSV
pipe = ChurnPipeline()
result = pipe.run("your_dataset.csv")

# See results
print(result["predictions"].head())
print(result["metrics"])

# Save predictions to file
pipe.save_predictions(result["predictions"], "predictions.csv")
```

## Main classes

### ChurnModel
Handles training and prediction.

```python
from churnlite import ChurnModel
import pandas as pd

model = ChurnModel()
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
labels = model.predict(X_test)  # uses 0.5 threshold by default
```

### ChurnPipeline
Runs the full workflow: load → train → predict → save.

```python
from churnlite import ChurnPipeline

pipe = ChurnPipeline()
result = pipe.run("dataset.csv", test_size=0.2, random_state=42)
```

## License

MIT
