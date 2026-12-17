"""Align predictions from both classifiers on the shared test split."""

import pandas as pd

from .config import SPLIT_PATH, TABLES_DIR


def align_test_predictions(rf_predictions):
    """Return a validated row-by-row comparison in the order of the shared split."""
    keys = ["dataset", "row_id"]
    split = pd.read_csv(SPLIT_PATH)
    paired = split.loc[split.split == "test", keys].copy()
    dt_predictions = pd.read_csv(TABLES_DIR / "dt_test_predictions.csv")
    for model, data in [("DT", dt_predictions), ("RF", rf_predictions)]:
        sample = data[keys + ["actual", "predicted"]].copy()
        if sample.isna().any().any() or sample.duplicated(keys).any():
            raise ValueError(f"{model}: missing values or duplicate test keys")
        sample["actual"] = sample.actual.astype(str)
        sample["predicted"] = sample.predicted.astype(str)
        sample = sample.rename(columns={"actual": f"actual_{model}", "predicted": model})
        paired = paired.merge(sample, how="left", on=keys, validate="one_to_one")
        if len(sample) != len(paired) or paired[model].isna().any():
            raise ValueError(f"{model}: rows do not match the shared test split")
    if not paired.actual_DT.equals(paired.actual_RF):
        raise ValueError("Test labels differ between models")
    paired["actual"] = paired.pop("actual_DT")
    for name, part in paired.groupby("dataset"):
        for model in ("DT", "RF"):
            if not part[model].isin(part.actual).all():
                raise ValueError(f"{model}: unknown predicted label for {name}")
    return paired[keys + ["actual", "DT", "RF"]]
