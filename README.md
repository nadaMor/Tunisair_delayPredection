# Tunisair flight delay prediction

This project explores Tunisair flight data and trains a regression model to predict
the `target` delay value. It uses only information expected to be available before
departure; `ID`, `STATUS`, and real arrival fields are not used as model features.

## Project status

Completed:

- Data exploration and feature engineering
- Chronological train/validation split
- Comparison of Ridge and histogram gradient boosting regressors
- Test predictions
- Saved fitted model and validation metrics
- Reusable Python training pipeline

The completed Ridge model achieved an MAE of **59.41 minutes** and an RMSE of
**136.78 minutes** on the chronological validation set.

## Setup

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Train and generate predictions

```powershell
python train_model.py
```

This creates:

- `submission.csv`: predictions for `data/Test.csv`
- `flight_delay_model.joblib`: the selected fitted model
- `model_metrics.json`: chronological validation metrics and selected model

The split is chronological: the earliest 80% is used for training and the latest 20%
is held out for validation.
