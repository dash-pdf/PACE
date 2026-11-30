"""PACE REQ-H5: Prediction Explainability Unit Tests."""

import pandas as pd

from src.evaluation.explainability import PredictionExplainer


def test_prediction_explainer_driver_attributions():
    """Verify local additive attribution breakdown and non-causal disclaimer."""
    features = ["grid_position", "dpi_rating", "dpi_uncertainty", "circuit_affinity_mean", "circuit_affinity_se", "cpi_pole_gap_pct", "cpi_reliability"]
    explainer = PredictionExplainer(features)

    driver_row = pd.Series({
        "grid_position": 3.0,
        "dpi_rating": 1725.4,
        "dpi_uncertainty": 42.5,
        "circuit_affinity_mean": 2.8,
        "circuit_affinity_se": 0.6,
        "cpi_pole_gap_pct": 0.0025,
        "cpi_reliability": 0.96,
    })

    out = explainer.explain_driver_prediction(
        driver_id="max_verstappen",
        driver_features=driver_row,
        predicted_rank=1,
        grid_position=3.0,
        model_name="ML_XGBoost_LambdaMART",
    )

    assert out["driver_id"] == "max_verstappen"
    assert out["predicted_rank"] == 1
    assert out["model_name"] == "ML_XGBoost_LambdaMART"
    assert "not causal weights" in out["note"].lower()

    factors = {a["factor"]: a for a in out["attributions"]}
    assert "Qualifying Grid Position" in factors
    assert factors["Qualifying Grid Position"]["impact"] == "Advantage"
    assert "Driver Skill (DPI)" in factors
    assert factors["Driver Skill (DPI)"]["impact"] == "Positive"
    assert "Historical Circuit Affinity" in factors
    assert factors["Historical Circuit Affinity"]["impact"] == "Strong Track Record"
    assert "Constructor Competitiveness" in factors
    assert factors["Constructor Competitiveness"]["impact"] == "Front-Runner"


def test_prediction_explainer_handles_partial_features():
    """Verify explainer gracefully handles missing optional feature columns."""
    explainer = PredictionExplainer(["grid_position"])
    out = explainer.explain_driver_prediction(
        driver_id="rookie_driver",
        driver_features=pd.Series({"grid_position": 14.0}),
        predicted_rank=16,
        grid_position=14.0,
        model_name="Statistical_Ridge",
    )
    assert len(out["attributions"]) == 1
    assert out["attributions"][0]["impact"] == "Disadvantage"
