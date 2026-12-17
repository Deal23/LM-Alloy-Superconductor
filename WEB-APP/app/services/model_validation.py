"""Composition-aware holdout and train-only model selection for the web trainer."""

import math
from numbers import Integral, Real

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

SEED = 42
GROUP_DECIMALS = 12
PILOT_FOLDS = 3
MIN_TUNING_GROUPS = 6
PILOT_TREE_CAP = 48


def composition_groups(X):
    """Return unique canonical vectors and a group ID per row, in X's feature order."""
    values = X.to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("原子分数必须为非负有限数值")
    totals = values.sum(axis=1)
    if not np.allclose(totals, 1.0, rtol=0, atol=1e-6):
        raise ValueError("原子分数每行之和必须为 1")
    canonical = np.round(values / totals[:, None], GROUP_DECIMALS)
    unique, inverse = np.unique(canonical, axis=0, return_inverse=True)
    return unique, inverse.reshape(-1)


def holdout_split(groups, mode, test_size):
    """Split row positions; in composition mode test_size applies to unique groups."""
    rows = np.arange(len(groups))
    if len(rows) < 2:
        raise ValueError("划分训练集和验证集至少需要 2 行样本")
    if mode == "composition":
        if np.all(groups == groups[0]):
            raise ValueError("按组成划分至少需要 2 个不同的组成；不会自动切换为按行划分")
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
        train, test = next(splitter.split(rows, groups=groups))
    elif mode == "row":
        train, test = train_test_split(rows, test_size=test_size, random_state=SEED)
    else:
        raise ValueError("validation_mode 必须为 composition 或 row")
    train_groups, test_groups = np.unique(groups[train]), np.unique(groups[test])
    validation = {
        "mode": mode,
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
        "overlap_groups": len(np.intersect1d(train_groups, test_groups, assume_unique=True)),
        "group_decimals": GROUP_DECIMALS,
        "seed": SEED,
    }
    return train, test, validation


def group_mae(y_true, y_pred, groups):
    """Each measured row counts equally within its composition; each composition gets one vote."""
    errors = np.abs(np.asarray(y_true) - y_pred)
    counts = np.bincount(groups)
    sums = np.bincount(groups, weights=errors)
    present = counts > 0
    score = float(np.mean(sums[present] / counts[present]))
    if not math.isfinite(score):
        raise ValueError("分组 MAE 不是有限数，请检查温度数据")
    return score


def holdout_metrics(y_true, y_pred, groups):
    y_true = np.asarray(y_true)
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    if not math.isfinite(mae) or not math.isfinite(rmse):
        raise ValueError("验证误差不是有限数，请检查温度数据")
    # sklearn's default constant-target score (0 or 1) is not a measured R².
    r2 = None
    if len(y_true) >= 2 and y_true.min() != y_true.max():
        score = float(r2_score(y_true, y_pred, force_finite=False))
        if math.isfinite(score):
            r2 = score
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "group_MAE": group_mae(y_true, y_pred, groups)}


def _effective_features(choice, feature_count):
    """Match the number of features tried by sklearn; integer 1 is *not* float 1.0."""
    if choice is None:
        return feature_count
    if choice == "sqrt":
        return math.isqrt(feature_count)
    if choice == "log2":
        return max(1, int(math.log2(feature_count)))
    if isinstance(choice, Integral) and not isinstance(choice, bool) and choice >= 1:
        return min(choice, feature_count)
    if isinstance(choice, Real) and not isinstance(choice, Integral) and 0 < choice <= 1:
        return max(1, int(choice * feature_count))
    raise ValueError("max_features 必须为 sqrt、log2、正整数、(0, 1] 内的小数或 null")


def tune_max_features(model_class, params, X_train, y_train, groups, auto_tune, progress=None):
    """Rank candidates by *pooled* out-of-fold group MAE. No outer test rows are inputs."""
    report = {"status": "off", "selected": None, "candidates": [], "folds": 0, "pilot_trees": 0}
    if not auto_tune:
        return report
    if len(np.unique(groups)) < MIN_TUNING_GROUPS:
        report["status"] = "insufficient_groups"
        if progress:
            progress("训练集不足 6 个组成，跳过调优", 10)
        return report

    # Keep the supplied baseline first, including when two settings try the same number of features.
    choices = {}
    for choice in (params["max_features"], 0.5, 1.0):
        choices.setdefault(_effective_features(choice, X_train.shape[1]), choice)
    folds = list(GroupKFold(n_splits=PILOT_FOLDS).split(X_train, groups=groups))
    pilot_trees = min(PILOT_TREE_CAP, params["n_estimators"])
    steps = len(choices) * len(folds)
    if progress:
        progress(f"按组成调优：{len(choices)} 个候选，{len(folds)} 折", 5)
    for i, (feature_count, choice) in enumerate(choices.items()):
        pilot_params = {**params, "n_estimators": pilot_trees, "max_features": choice}
        oof = np.empty(len(groups), dtype=np.float64)
        for j, (fit, valid) in enumerate(folds):
            # Serial pilots keep even the order of floating-point prediction sums deterministic.
            model = model_class(**pilot_params, n_jobs=1)
            model.fit(X_train.iloc[fit], y_train.iloc[fit])
            oof[valid] = model.predict(X_train.iloc[valid])
            if progress:
                done = i * len(folds) + j + 1
                progress(f"分组调优：max_features={choice}，第 {j+1}/{len(folds)} 折", 5 + 5 * done // steps)
        report["candidates"].append({"max_features": choice, "features_per_split": feature_count,
                                     "group_MAE": group_mae(y_train, oof, groups)})

    # min is stable: an exact tie cannot displace the baseline.
    best = min(report["candidates"], key=lambda candidate: candidate["group_MAE"])
    report.update(status="selected", selected=best["max_features"], features_per_split=best["features_per_split"],
                  folds=len(folds), pilot_trees=pilot_trees)
    return report
