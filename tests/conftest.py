import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from fabric_predictor.config import (
    CANONICAL_UNITS,
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    FIELD_SCHEMA,
    NUMERIC_FEATURES,
    TARGET_UNIT,
)
from fabric_predictor.preprocessing import build_preprocessor


@pytest.fixture
def sample_frame():
    rng = np.random.default_rng(7)
    rows = 30
    cotton_ratio = rng.uniform(0, 100, rows)
    data = {
        "cotton_ratio": cotton_ratio,
        "polyester_ratio": 100 - cotton_ratio,
        "warp_yarn_linear_density": rng.uniform(8, 45, rows),
        "weft_yarn_linear_density": rng.uniform(8, 45, rows),
        "warp_density": rng.uniform(150, 500, rows),
        "weft_density": rng.uniform(120, 400, rows),
        "fabric_weight": rng.uniform(80, 350, rows),
        "thickness": rng.uniform(0.15, 1.5, rows),
        "porosity": rng.uniform(15, 75, rows),
        "finishing_temperature": rng.uniform(20, 190, rows),
        "finishing_time": rng.uniform(0, 20, rows),
        "fiber_type": ["cotton", "polyester"] * 15,
        "weave_type": ["plain", "twill", "satin"] * 10,
        "finishing_type": ["none", "softener", "resin"] * 10,
    }
    frame = pd.DataFrame(data)
    frame["air_permeability"] = (
        100
        + 4 * frame["porosity"]
        - 0.1 * frame["warp_density"]
        - 0.1 * frame["weft_density"]
        + rng.normal(0, 1, rows)
    )
    return frame


@pytest.fixture
def canonical_input_units():
    return {column: CANONICAL_UNITS[column] for column in NUMERIC_FEATURES}


@pytest.fixture
def fitted_artifacts(sample_frame):
    model = Pipeline([("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)), ("model", Ridge())])
    model.fit(sample_frame[FEATURE_COLUMNS], sample_frame["air_permeability"])
    metadata = {
        "features": FEATURE_COLUMNS, "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES, "target": "air_permeability",
        "prediction_enabled": True, "prediction_blocking_reasons": [],
        "canonical_units": {c: CANONICAL_UNITS[c] for c in NUMERIC_FEATURES},
        "field_schema": {c: FIELD_SCHEMA[c] for c in FEATURE_COLUMNS},
        "target_unit": TARGET_UNIT,
        "numeric_ranges": {c: {"min": float(sample_frame[c].min()), "max": float(sample_frame[c].max())} for c in NUMERIC_FEATURES},
        "categorical_values": {c: sorted(sample_frame[c].unique().tolist()) for c in CATEGORICAL_FEATURES},
    }
    return model, metadata
