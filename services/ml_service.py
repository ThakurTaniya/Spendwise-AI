"""Loads the trained models and serves predictions + performance data."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from services.errors import ModelNotReadyError, ValidationError
from services.utils import format_money, to_number

FIELD_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "year_in_school": "Year in school",
    "major": "Major",
    "preferred_payment_method": "Payment method",
    "monthly_income": "Monthly income",
    "financial_aid": "Financial aid",
}


class MLService:
    def __init__(self, models_dir: Path, currency: str = "₹"):
        self.models_dir = Path(models_dir)
        self.currency = currency
        self._meta = None
        self._models = None

    # ---------- loading ----------
    def _load(self):
        if self._meta is not None:
            return
        meta_path = self.models_dir / "model_metadata.json"
        models_path = self.models_dir / "all_models.pkl"
        if not meta_path.exists() or not models_path.exists():
            raise ModelNotReadyError(
                "Trained models were not found. Run  python train_model.py  in the project folder first."
            )
        try:
            self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self._models = joblib.load(models_path)
        except Exception as exc:  # corrupted / version mismatch
            self._meta = self._models = None
            raise ModelNotReadyError(
                f"Could not load the saved models ({exc}). Re-run  python train_model.py  to rebuild them."
            )

    @property
    def ready(self) -> bool:
        try:
            self._load()
            return True
        except ModelNotReadyError:
            return False

    @property
    def metadata(self) -> dict:
        self._load()
        return self._meta

    # ---------- info for pages ----------
    def form_options(self) -> dict:
        m = self.metadata
        return {"categories": m["categories"], "input_ranges": m["input_ranges"]}

    def performance(self) -> dict:
        m = self.metadata
        ranked = sorted(m["metrics"], key=lambda r: r["R2"], reverse=True)
        return {
            "metrics": ranked,
            "best_model": m["best_model"],
            "baseline": m["baseline"],
            "selection_rule": m["selection_rule"],
            "importance": m["permutation_importance"],
            "feature_columns": m["feature_columns"],
            "excluded": m["excluded_to_avoid_leakage"],
            "n_train": m["n_train"],
            "n_test": m["n_test"],
            "trained_at": m["trained_at"],
            "target_stats": m["target_stats"],
            "target_definition": m["target_definition"],
            "reliability": self._reliability(self._best_metrics()["R2"]),
        }

    def _best_metrics(self) -> dict:
        best = self.metadata["best_model"]
        return next(r for r in self.metadata["metrics"] if r["model"] == best)

    @staticmethod
    def _reliability(r2: float) -> str:
        if r2 < 0.1:
            return "low"
        if r2 < 0.5:
            return "moderate"
        return "good"

    # ---------- validation ----------
    def validate(self, payload: dict) -> dict:
        if not isinstance(payload, dict):
            raise ValidationError("Request body must be a JSON object.")
        m = self.metadata
        errors, clean, warnings = {}, {}, []

        def run(field, **kw):
            try:
                return to_number(payload.get(field), FIELD_LABELS[field], **kw)
            except ValidationError as e:
                errors[field] = next(iter(e.details.values()), e.message)

        clean["age"] = run("age", minimum=15, maximum=100)
        clean["monthly_income"] = run("monthly_income", minimum=0, maximum=10_000_000)
        clean["financial_aid"] = run("financial_aid", minimum=0, maximum=10_000_000)
        for col, allowed in m["categories"].items():
            val = payload.get(col)
            if val not in allowed:
                errors[col] = f"Choose one of: {', '.join(allowed)}"
            clean[col] = val
        if errors:
            raise ValidationError("Please correct the highlighted fields.", details=errors)

        for col in m["numeric_features"]:
            lo, hi = m["input_ranges"][col]
            if not lo <= clean[col] <= hi:
                warnings.append(
                    f"{FIELD_LABELS[col]} is outside the range the models were trained on "
                    f"({lo:g} to {hi:g}), so the estimate is an extrapolation."
                )
        return {"values": clean, "warnings": warnings}

    # ---------- prediction ----------
    def _vector(self, values: dict) -> pd.DataFrame:
        m = self.metadata
        row = {c: 0.0 for c in m["feature_columns"]}
        for col in m["numeric_features"]:
            row[col] = float(values[col])
        for col, baseline in m["baseline_categories"].items():
            if values[col] != baseline:
                row[f"{col}_{values[col]}"] = 1.0  # same one-hot scheme as training
        return pd.DataFrame([row], columns=m["feature_columns"])

    def predict(self, payload: dict) -> dict:
        self._load()
        checked = self.validate(payload)
        values, warnings = checked["values"], checked["warnings"]
        X = self._vector(values)
        meta = self._meta
        best_name = meta["best_model"]

        per_model = []
        for name, model in self._models.items():
            per_model.append({"model": name, "prediction": round(float(model.predict(X)[0]), 2),
                              "is_best": name == best_name})
        prediction = next(p["prediction"] for p in per_model if p["is_best"])

        best = self._best_metrics()
        mean = meta["target_stats"]["mean"]
        reliability = self._reliability(best["R2"])
        sym = self.currency
        explanation = [
            f"Using {best_name}, the estimated total expenses for this profile is "
            f"{format_money(prediction, sym)}.",
            f"That is {format_money(abs(prediction - mean), sym)} "
            f"{'above' if prediction >= mean else 'below'} the dataset average of "
            f"{format_money(mean, sym)}.",
            f"On held-out test data this model's typical error (MAE) was about "
            f"{format_money(best['MAE'], sym)}.",
        ]
        if reliability == "low":
            explanation.append(
                f"Important: its R² score is {best['R2']:.3f}. A score at or below zero means the model is "
                f"no better than simply guessing the average for everyone, so the inputs in this dataset do "
                f"not explain total expenses. Treat this number as a rough reference, not a forecast."
            )
            warnings.append("Low reliability: R² ≤ 0.1 on the test set (see Model Performance).")
        return {
            "prediction": prediction,
            "model": best_name,
            "all_models": per_model,
            "metrics": best,
            "dataset_mean": round(mean, 2),
            "difference_from_mean": round(prediction - mean, 2),
            "reliability": reliability,
            "warnings": warnings,
            "explanation": explanation,
            "inputs": values,
        }
