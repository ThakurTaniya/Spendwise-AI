"""Train the SpendWise regression models.

This script reproduces the FINAL (leak-free) section of Student_Spending_Analysis.ipynb:

  * target  = total_expenses = sum of the 10 expense columns
  * features = age, monthly_income, financial_aid + one-hot(gender, year_in_school,
    major, preferred_payment_method) with drop_first=True  (14 columns)
  * the 10 expense columns are NOT features (using them leaks the target: R2 = 1.0)
  * 80/20 split, random_state=42, no scaling
  * models: Linear Regression, Decision Tree, Random Forest(100), Gradient Boosting
  * best model = highest R2 on the test set (same rule as the notebook)

A "predict the training mean" baseline is also evaluated for reference only; it is never
eligible to be "best", so the notebook's selection rule is unchanged.

Run:  python train_model.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from config import Config

EXPENSE_COLUMNS = [
    "tuition", "housing", "food", "transportation", "books_supplies",
    "entertainment", "personal_care", "technology", "health_wellness", "miscellaneous",
]
CATEGORICAL_COLUMNS = ["gender", "year_in_school", "major", "preferred_payment_method"]
NUMERIC_FEATURES = ["age", "monthly_income", "financial_aid"]
TARGET = "total_expenses"
RANDOM_STATE = 42


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")
    missing = [c for c in EXPENSE_COLUMNS + CATEGORICAL_COLUMNS + NUMERIC_FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing expected columns: {missing}")
    df[TARGET] = df[EXPENSE_COLUMNS].sum(axis=1)
    return df


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    encoded = pd.get_dummies(df, columns=CATEGORICAL_COLUMNS, drop_first=True)
    X = encoded.drop(columns=EXPENSE_COLUMNS + [TARGET]).astype(float)
    y = encoded[TARGET].astype(float)
    return X, y


def _metrics(y_true, y_pred) -> dict:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def train(data_path: Path, out_dir: Path, verbose: bool = True) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_dataset(Path(data_path))
    X, y = build_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
    }

    results, importances = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        m = _metrics(y_test, model.predict(X_test))
        results.append({"model": name, **m})
        perm = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE)
        importances[name] = [
            {"feature": f, "importance": float(v)}
            for f, v in sorted(zip(X.columns, perm.importances_mean), key=lambda t: t[1], reverse=True)
        ]
        if verbose:
            print(f"{name:20s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} R2={m['R2']:.4f}")

    baseline = DummyRegressor(strategy="mean").fit(X_train, y_train)
    baseline_metrics = _metrics(y_test, baseline.predict(X_test))

    best = max(results, key=lambda r: r["R2"])
    best_name = best["model"]

    categories = {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL_COLUMNS}
    metadata = {
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "n_rows": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_size": 0.2,
        "random_state": RANDOM_STATE,
        "target": TARGET,
        "target_definition": "Sum of: " + ", ".join(EXPENSE_COLUMNS),
        "feature_columns": list(X.columns),
        "excluded_to_avoid_leakage": EXPENSE_COLUMNS,
        "numeric_features": NUMERIC_FEATURES,
        "categories": categories,
        "baseline_categories": {c: v[0] for c, v in categories.items()},
        "input_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in NUMERIC_FEATURES},
        "target_stats": {
            "mean": float(df[TARGET].mean()), "min": float(df[TARGET].min()),
            "max": float(df[TARGET].max()), "std": float(df[TARGET].std()),
        },
        "metrics": results,
        "baseline": {"name": "Predict training mean (reference only)", **baseline_metrics},
        "best_model": best_name,
        "selection_rule": "Highest R2 on the test set (same rule as the notebook)",
        "permutation_importance": importances,
    }

    joblib.dump(models[best_name], out_dir / "best_model.pkl")
    joblib.dump(models, out_dir / "all_models.pkl")
    (out_dir / "model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    pd.DataFrame(results).to_csv(out_dir / "model_comparison.csv", index=False)

    if verbose:
        print(f"\nBest model (highest R2): {best_name}  R2={best['R2']:.4f}")
        if best["R2"] <= 0:
            print("WARNING: best R2 <= 0 -> the models do not beat predicting the average. "
                  "This matches the notebook: these inputs carry no usable signal for total expenses.")
        print(f"Saved artifacts to: {out_dir}")
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(Config.DATA_PATH))
    parser.add_argument("--out", default=str(Config.MODELS_DIR))
    args = parser.parse_args()
    if not Path(args.data).exists():
        sys.exit(f"Dataset not found: {args.data}\nPut student_spending.csv inside the data/ folder.")
    train(Path(args.data), Path(args.out))
