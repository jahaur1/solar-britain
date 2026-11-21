
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from autogluon.tabular import TabularPredictor

from solar_baseline import TEST_PATH, add_neighbor_hours, generation_from_cf, make_features

ROOT = Path(r"D:\Project\competitions")
FEATURES = ROOT / "ag_features.csv"
BACKUP = ROOT / "submission_lgbm_145.csv"
SUBMISSION = ROOT / "submission.csv"
MODEL_PATH = ROOT / "ag_models" / "submit_full"
TUNE_DAYS = 90

HYPERPARAMETERS = {
    "GBM": [
        {
            "extra_trees": True,
            "feature_fraction": 0.9773131270704629,
            "learning_rate": 0.010534290864227067,
            "min_data_in_leaf": 21,
            "num_leaves": 111,
            "ag_args": {"name_suffix": "_r30"},
        }
    ],
    "CAT": [
        {
            "depth": 8,
            "grow_policy": "SymmetricTree",
            "l2_leaf_reg": 3.3274013177541373,
            "learning_rate": 0.017301189655111057,
            "max_ctr_complexity": 5,
            "one_hot_max_size": 10,
            "ag_args": {"name_suffix": "_r13"},
        }
    ],
    "XGB": [
        {
            "colsample_bytree": 0.516652313273348,
            "enable_categorical": True,
            "learning_rate": 0.007158072983547058,
            "max_depth": 9,
            "min_child_weight": 0.8567068904025429,
            "ag_args": {"name_suffix": "_r98"},
        }
    ],
}

def main():
    if not BACKUP.exists():
        shutil.copyfile(SUBMISSION, BACKUP)
        print(f"kept the 145.0 file at {BACKUP}", flush=True)

    train = pd.read_csv(FEATURES)
    train["dt"] = pd.to_datetime(train["dt"], utc=True)
    tune_start = train["dt"].max() - pd.Timedelta(days=TUNE_DAYS)
    fit = train[train["dt"] < tune_start].drop(columns=["dt"])
    tune = train[train["dt"] >= tune_start].drop(columns=["dt"])
    print(f"rows fit {len(fit)}  tune {len(tune)}  from {tune_start}", flush=True)

    predictor = TabularPredictor(
        label="cf",
        problem_type="regression",
        eval_metric="mean_absolute_error",
        path=str(MODEL_PATH),
        sample_weight="weight",
        weight_evaluation=True,
        verbosity=2,
    )
    predictor.fit(
        train_data=fit,
        tuning_data=tune,
        time_limit=1200,
        hyperparameters=HYPERPARAMETERS,
        num_bag_folds=0,
        num_stack_levels=0,
        dynamic_stacking=False,
        auto_stack=False,
        refit_full="best",
        set_best_to_refit_full=True,
        fit_weighted_ensemble=True,
    )

    test = pd.read_csv(TEST_PATH)
    test["dt"] = pd.to_datetime(test["datetime_utc"], utc=True)
    test_by_time = test.sort_values("dt")
    feature_cols = [c for c in train.columns if c not in ("dt", "cf", "weight")]
    train_feat = train[feature_cols]
    x_test_by_time = add_neighbor_hours(make_features(test_by_time), prepend=train_feat.iloc[-4:])
    x_test = x_test_by_time.copy()
    x_test.index = test_by_time.index.to_numpy()
    x_test = x_test.sort_index()
    if list(x_test.columns) != feature_cols:
        raise RuntimeError("test feature columns do not match the training table")
    if not np.allclose(x_test["installed_capacity_mwp"], test["installed_capacity_mwp"]):
        raise RuntimeError("test feature rows are not in submission order")

    pred_cf = predictor.predict(x_test)
    pred_mw = generation_from_cf(np.asarray(pred_cf, dtype=float), test, x_test)
    submission = pd.DataFrame({"id": test["id"], "generation_mw": np.round(pred_mw, 4)})
    if not submission["id"].equals(test["id"]):
        raise RuntimeError("submission ids do not match the test file")
    if submission["generation_mw"].isna().any() or (submission["generation_mw"] < 0).any():
        raise RuntimeError("submission has nulls or negatives")

    old = pd.read_csv(BACKUP)
    gap = float(np.mean(np.abs(submission["generation_mw"] - old["generation_mw"])))
    print(
        f"test pred MW  mean {pred_mw.mean():.1f}  max {pred_mw.max():.1f}  "
        f"zeros {(pred_mw == 0).mean():.3f}",
        flush=True,
    )
    print(f"mean abs diff vs 145.0 file {gap:.2f} MW", flush=True)
    submission.to_csv(SUBMISSION, index=False)
    print(f"wrote {SUBMISSION}  rows {len(submission)}", flush=True)

if __name__ == "__main__":
    main()
