import numpy as np

from fabric_predictor.config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES
from fabric_predictor.preprocessing import build_preprocessor


def test_preprocessed_data_has_no_missing(sample_frame):
    frame = sample_frame.copy()
    frame.loc[0, "porosity"] = np.nan
    frame.loc[1, "weave_type"] = None
    transformed = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit_transform(frame[FEATURE_COLUMNS])
    assert not np.isnan(transformed).any()


def test_unknown_category_does_not_crash(sample_frame):
    processor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES).fit(sample_frame[FEATURE_COLUMNS])
    new = sample_frame[FEATURE_COLUMNS].iloc[[0]].copy()
    new.loc[:, "weave_type"] = "unknown_weave"
    assert processor.transform(new).shape[0] == 1
