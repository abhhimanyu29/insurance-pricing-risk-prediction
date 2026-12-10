import importlib.util
from pathlib import Path
import pandas as pd
import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "train.py"
SPEC = importlib.util.spec_from_file_location("insurance_train", MODULE)
TRAIN = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TRAIN)

def test_load_data_deduplicates_and_selects_expected_columns(tmp_path):
    source = pd.DataFrame({
        "age": [20, 20], "sex": ["female", "female"], "bmi": [22.0, 22.0],
        "children": [0, 0], "smoker": ["no", "no"], "region": ["northwest", "northwest"],
        "charges": [1000.0, 1000.0], "unused": [1, 1]
    })
    path = tmp_path / "insurance.csv"
    source.to_csv(path, index=False)
    actual = TRAIN.load_data(path)
    assert len(actual) == 1
    assert actual.columns.tolist() == TRAIN.FEATURES + [TRAIN.TARGET]

def test_load_data_rejects_non_positive_target(tmp_path):
    source = pd.DataFrame({
        "age": [20], "sex": ["female"], "bmi": [22.0], "children": [0],
        "smoker": ["no"], "region": ["northwest"], "charges": [0.0]
    })
    path = tmp_path / "insurance.csv"
    source.to_csv(path, index=False)
    with pytest.raises(ValueError, match="strictly positive"):
        TRAIN.load_data(path)
