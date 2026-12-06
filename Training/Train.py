'''
Ryan McLister
Junior Design Final Project
Step 1 of modeling: time-based split, baselines, logistic + linear regression
'''

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

DATA = Path("data/processed/games_features.csv")
WIN_TARGET = "HOME_WIN_TARGET"
MARGIN_TARGET = "HOME_MARGIN"


# ---------- Load + split ----------
def load_and_split():
    df = pd.read_csv(DATA, parse_dates=["GAME_DATE"])
    feature_cols = [c for c in df.columns if c.startswith("DIFF_")]  # inputs only

    seasons = [int(s) for s in sorted(df["SEASON_ID"].unique())]
    current, test_season, train_seasons = seasons[-1], seasons[-2], seasons[:-2]
    print(f"Train seasons: {train_seasons} | Test season: {test_season} | "
          f"Held out (current): {current}")

    train = df[df["SEASON_ID"].isin(train_seasons)]
    test = df[df["SEASON_ID"] == test_season]
    current_df = df[df["SEASON_ID"] == current]
    print(f"Train games: {len(train)} | Test games: {len(test)} | "
          f"Current-season games: {len(current_df)}")
    return train, test, current_df, feature_cols


# ---------- Baselines ----------
def run_baselines(train, test):
    print("\n=== BASELINES (test set) ===")
    y_true = test[WIN_TARGET]

    always_home = np.ones(len(test))
    print(f"Always pick home:         acc = {accuracy_score(y_true, always_home):.3f}")

    better_record = (test["DIFF_SZN_WIN_PCT"] >= 0).astype(int)  # ties -> home
    print(f"Pick better record:       acc = {accuracy_score(y_true, better_record):.3f}")

    mean_margin = train[MARGIN_TARGET].mean()
    mae = mean_absolute_error(test[MARGIN_TARGET], np.full(len(test), mean_margin))
    print(f"Always predict avg margin ({mean_margin:+.2f}): MAE = {mae:.2f}")


# ---------- Models ----------
def run_models(train, test, feature_cols):
    # Scale using TRAIN statistics only
    scaler = StandardScaler().fit(train[feature_cols])
    X_train = scaler.transform(train[feature_cols])
    X_test = scaler.transform(test[feature_cols])

    # --- Logistic regression: winner ---
    print("\n=== LOGISTIC REGRESSION (winner) ===")
    logreg = LogisticRegression(max_iter=1000)
    logreg.fit(X_train, train[WIN_TARGET])
    prob = logreg.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    print(f"Accuracy: {accuracy_score(test[WIN_TARGET], pred):.3f}")
    print(f"Log loss: {log_loss(test[WIN_TARGET], prob):.3f}  "
          f"(coin flip = 0.693; lower is better)")

    # --- Linear regression: margin ---
    print("\n=== LINEAR REGRESSION (margin) ===")
    linreg = LinearRegression()
    linreg.fit(X_train, train[MARGIN_TARGET])
    margin_pred = linreg.predict(X_test)
    print(f"MAE:  {mean_absolute_error(test[MARGIN_TARGET], margin_pred):.2f}")
    print(f"RMSE: {np.sqrt(mean_squared_error(test[MARGIN_TARGET], margin_pred)):.2f}")
    sign_acc = accuracy_score(test[WIN_TARGET], (margin_pred > 0).astype(int))
    print(f"Winner accuracy implied by margin sign: {sign_acc:.3f}")

    # --- What is the model leaning on? ---
    coefs = pd.DataFrame({
        "feature": feature_cols,
        "logreg_coef": logreg.coef_[0],
        "linreg_coef": linreg.coef_,
    }).sort_values("logreg_coef", key=np.abs, ascending=False)
    print("\nStandardized coefficients (bigger magnitude = more influence):")
    print(coefs.to_string(index=False))

    return scaler, logreg, linreg


if __name__ == "__main__":
    train, test, current_df, feature_cols = load_and_split()
    run_baselines(train, test)
    run_models(train, test, feature_cols)