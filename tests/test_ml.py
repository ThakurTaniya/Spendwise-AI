import joblib
import pandas as pd
import pytest

import train_model
from services.errors import ModelNotReadyError, ValidationError
from services.ml_service import MLService

GOOD = {"age": 20, "gender": "Male", "year_in_school": "Junior", "major": "Computer Science",
        "monthly_income": 1000, "financial_aid": 500, "preferred_payment_method": "Mobile Payment App"}


def test_metrics_match_notebook(trained_dir):
    ml = MLService(trained_dir)
    lr = next(m for m in ml.metadata["metrics"] if m["model"] == "Linear Regression")
    assert lr["MAE"] == pytest.approx(765.0218, abs=1e-3)
    assert lr["RMSE"] == pytest.approx(891.4640, abs=1e-3)
    assert lr["R2"] == pytest.approx(-0.0317, abs=1e-4)
    assert ml.metadata["best_model"] == "Linear Regression"


def test_no_target_leakage(trained_dir):
    meta = MLService(trained_dir).metadata
    assert len(meta["feature_columns"]) == 14
    for col in meta["excluded_to_avoid_leakage"]:
        assert col not in meta["feature_columns"]
    assert "total_expenses" not in meta["feature_columns"]


def test_baseline_is_reference_only(trained_dir):
    meta = MLService(trained_dir).metadata
    assert meta["best_model"] in [m["model"] for m in meta["metrics"]]
    assert "baseline" not in [m["model"].lower() for m in meta["metrics"]]


def test_prediction_matches_saved_model(trained_dir):
    ml = MLService(trained_dir)
    result = ml.predict(GOOD)
    model = joblib.load(trained_dir / "best_model.pkl")
    row = {c: 0.0 for c in ml.metadata["feature_columns"]}
    row.update({"age": 20, "monthly_income": 1000, "financial_aid": 500, "gender_Male": 1.0,
                "year_in_school_Junior": 1.0, "major_Computer Science": 1.0,
                "preferred_payment_method_Mobile Payment App": 1.0})
    expected = float(model.predict(pd.DataFrame([row]))[0])
    assert result["prediction"] == pytest.approx(expected, abs=0.01)
    assert len(result["all_models"]) == 4 and sum(m["is_best"] for m in result["all_models"]) == 1
    assert result["reliability"] == "low" and result["warnings"]


def test_baseline_category_encodes_as_all_zero(trained_dir):
    ml = MLService(trained_dir)
    X = ml._vector({**GOOD, "gender": "Female", "year_in_school": "Freshman", "major": "Biology",
                    "preferred_payment_method": "Cash"})
    assert X.drop(columns=["age", "monthly_income", "financial_aid"]).sum().sum() == 0


@pytest.mark.parametrize("bad", [
    {"age": "abc"}, {"age": 5}, {"monthly_income": -1}, {"financial_aid": ""}, {"gender": "Robot"},
    {"major": None}, {"monthly_income": float("inf")}, {"age": True},
])
def test_invalid_inputs_rejected(trained_dir, bad):
    with pytest.raises(ValidationError):
        MLService(trained_dir).predict({**GOOD, **bad})


def test_out_of_range_gives_warning(trained_dir):
    r = MLService(trained_dir).predict({**GOOD, "age": 40})
    assert any("outside the range" in w for w in r["warnings"])


def test_missing_model_files_give_helpful_error(tmp_path):
    with pytest.raises(ModelNotReadyError, match="train_model.py"):
        MLService(tmp_path).predict(GOOD)


def test_dataset_loads_and_target_is_sum():
    df = train_model.load_dataset(train_model.Config.DATA_PATH)
    assert len(df) == 1000
    assert (df["total_expenses"] == df[train_model.EXPENSE_COLUMNS].sum(axis=1)).all()
