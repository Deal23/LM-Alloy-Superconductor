"""Regenerate all training-result figures from saved tables and the current model."""
import argparse
import json

import joblib
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    from .. import train

    metrics = json.loads((train.TABLE_DIR / "metrics.json").read_text(encoding="utf-8"))
    if train.sha256(train.DATA) != metrics.get("data_sha256"):
        raise SystemExit("dataset SHA256 does not match metrics.json; cannot reconstruct the saved holdout")
    comparison = pd.read_csv(train.TABLE_DIR / "model_comparison.csv")
    fold_table = pd.read_csv(train.TABLE_DIR / "model_comparison_folds.csv")
    tuning_results = pd.read_csv(train.TABLE_DIR / "tuning_results.csv")
    repeated_summary = pd.read_csv(train.TABLE_DIR / "repeated_cv_summary.csv")

    _, X, y, groups, _ = train.load_data()
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=metrics["holdout_size"],
        random_state=metrics["random_state"],
    )
    _, test_idx = next(splitter.split(X, y, groups=groups))
    model = joblib.load(train.MODEL_DIR / "model.joblib")
    pred = model.predict(X.iloc[test_idx])
    holdout_metrics = train.evaluate(y.iloc[test_idx], pred)

    train.save_plots(
        comparison,
        fold_table,
        tuning_results,
        repeated_summary,
        y.iloc[test_idx],
        pred,
        holdout_metrics,
    )
    print(f"saved -> {train.FIG_DIR.relative_to(train.ROOT)}/model_*.png")


if __name__ == "__main__":
    main()
