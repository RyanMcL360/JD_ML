'''
Ryan McLister
Junior Design Final Project
Walk-forward evaluation: for each season, train on all earlier seasons and test on it.
Shows how stable the accuracy is across seasons, not just on one lucky split.
'''

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import log_loss, mean_absolute_error
from sklearn.preprocessing import StandardScaler

from Training.Train import DATA, MARGIN_TARGET, WIN_TARGET

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

# Add more models here and they get evaluated in every fold automatically.
CLASSIFIERS = {
    "LogReg": lambda: LogisticRegression(max_iter=1000),
    "RF": lambda: RandomForestClassifier(n_estimators=300, max_depth=5,
                                         min_samples_leaf=20, random_state=42, n_jobs=-1),
}
REGRESSORS = {
    "LinReg": lambda: LinearRegression(),
    "RF": lambda: RandomForestRegressor(n_estimators=300, max_depth=5,
                                        min_samples_leaf=20, random_state=42, n_jobs=-1),
}


def season_label(season_id):
    """22024 -> '2024-25'"""
    start = season_id % 10000
    return f"{start}-{(start + 1) % 100:02d}"


def evaluate_fold(df, feature_cols, train_seasons, test_season):
    train = df[df["SEASON_ID"].isin(train_seasons)]
    test = df[df["SEASON_ID"] == test_season]

    scaler = StandardScaler().fit(train[feature_cols])      # train stats only
    Xtr = scaler.transform(train[feature_cols])
    Xte = scaler.transform(test[feature_cols])
    y = test[WIN_TARGET].to_numpy()
    n = len(test)

    row = {
        "test_season": season_label(test_season),
        "n_train": len(train),
        "n_test": n,
        "always_home": np.mean(y == 1),
        "better_record": np.mean((test["DIFF_SZN_WIN_PCT"] >= 0).astype(int).to_numpy() == y),
    }

    for name, make in CLASSIFIERS.items():
        model = make().fit(Xtr, train[WIN_TARGET])
        prob = model.predict_proba(Xte)[:, 1]
        acc = np.mean((prob >= 0.5).astype(int) == y)
        row[f"{name}_acc"] = acc
        row[f"{name}_se"] = np.sqrt(acc * (1 - acc) / n)    # sampling noise on accuracy
        row[f"{name}_logloss"] = log_loss(y, prob)

    for name, make in REGRESSORS.items():
        model = make().fit(Xtr, train[MARGIN_TARGET])
        row[f"{name}_MAE"] = mean_absolute_error(test[MARGIN_TARGET], model.predict(Xte))
    row["MAE_baseline"] = mean_absolute_error(
        test[MARGIN_TARGET], np.full(n, train[MARGIN_TARGET].mean()))
    return row


def main():
    df = pd.read_csv(DATA, parse_dates=["GAME_DATE"])
    feature_cols = [c for c in df.columns if c.startswith("DIFF_")]
    seasons = [int(s) for s in sorted(df["SEASON_ID"].unique())]
    print(f"Seasons found: {[season_label(s) for s in seasons]}")
    print(f"Features ({len(feature_cols)}): {feature_cols}\n")

    rows = []
    for i in range(1, len(seasons)):           # need at least one training season
        rows.append(evaluate_fold(df, feature_cols, seasons[:i], seasons[i]))
    results = pd.DataFrame(rows)

    print(results.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    # Pooled metrics (weighted by games) across all test folds
    w = results["n_test"]
    print("\n=== POOLED ACROSS ALL TEST SEASONS ===")
    print(f"Total test games: {w.sum()}")
    for col in ["always_home", "better_record"] + [f"{m}_acc" for m in CLASSIFIERS]:
        print(f"{col:<22} {np.average(results[col], weights=w):.3f}")
    for m in CLASSIFIERS:
        print(f"{m} log loss".ljust(22) + f"{np.average(results[f'{m}_logloss'], weights=w):.3f}")
    for m in REGRESSORS:
        print(f"{m} margin MAE".ljust(22) + f"{np.average(results[f'{m}_MAE'], weights=w):.2f}")
    print("Baseline MAE".ljust(22) + f"{np.average(results['MAE_baseline'], weights=w):.2f}")

    small = results[results["n_test"] < 500]
    if len(small):
        print(f"\nNote: {', '.join(small['test_season'])} has under 500 test games "
              f"(partial season), so its accuracy is noisy. Check the _se columns.")

    out = RESULTS_DIR / "walk_forward_results.csv"
    results.to_csv(out, index=False)
    print(f"\nSaved -> {out}")


if __name__ == "__main__":
    main()