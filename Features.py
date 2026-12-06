'''
Ryan McLister
Junior Design Final Project
Feature engineering: raw game logs -> one row per game with pre-game features
Reads data/raw/, writes data/processed/games_features.csv
'''

from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
PROC_DIR = Path("data/processed")
PROC_DIR.mkdir(parents=True, exist_ok=True)

WINDOW = 10        # rolling window for recent form
MIN_GAMES = 10     # drop games where either team has played fewer than this
MAX_REST = 7       # cap rest days (long breaks aren't more rested in a useful way)

# Base stat columns; each gets a season-to-date (SZN_) and last-N (L10_) version
BASE_STATS = {"WIN": "WIN_PCT", "PTS": "PPG", "PTS_ALLOWED": "PAPG"}


# ---------- 1. Load + clean ----------
def load_raw():
    files = sorted(RAW_DIR.glob("game_log_*_regular_season.csv"))
    if not files:
        raise FileNotFoundError(f"No game logs found in {RAW_DIR}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def clean_game_log(df):
    df = df.copy()
    df = df.dropna(subset=["WL"])                       # skip unfinished games
    df = df.drop_duplicates(subset=["GAME_ID", "TEAM_ID"])
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    df["IS_HOME"] = df["MATCHUP"].str.contains("vs.", regex=False).astype(int)
    df["WIN"] = (df["WL"] == "W").astype(int)
    df["PTS_ALLOWED"] = df["PTS"] - df["PLUS_MINUS"]
    # Sort so that shift/rolling operate in true chronological order per team
    df = df.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
    return df


# ---------- 2. Per-team "before this game" features ----------
def add_team_features(df):
    """Every feature uses shift(1) first, so a game never sees its own result."""
    df = df.copy()
    by_season = df.groupby(["TEAM_ID", "SEASON_ID"], sort=False)

    # Games this team has already played this season (before this one)
    df["GAMES_PLAYED"] = by_season.cumcount()

    for col, name in BASE_STATS.items():
        df[f"SZN_{name}"] = by_season[col].transform(
            lambda s: s.shift(1).expanding().mean()
        )
        df[f"L{WINDOW}_{name}"] = by_season[col].transform(
            lambda s: s.shift(1).rolling(WINDOW, min_periods=1).mean()
        )

    # Rest days since previous game (across seasons is fine; caps handle offseason)
    gap = df.groupby("TEAM_ID", sort=False)["GAME_DATE"].diff().dt.days
    df["REST_DAYS"] = gap.fillna(MAX_REST).clip(upper=MAX_REST)
    df["BACK_TO_BACK"] = (df["REST_DAYS"] == 1).astype(int)
    return df


FEATURE_COLS = (
    [f"SZN_{n}" for n in BASE_STATS.values()]
    + [f"L{WINDOW}_{n}" for n in BASE_STATS.values()]
    + ["REST_DAYS", "BACK_TO_BACK"]
)


# ---------- 3. Pivot to one row per game ----------
def pivot_to_games(df):
    team_cols = ["TEAM_ID", "TEAM_ABBREVIATION", "GAMES_PLAYED"] + FEATURE_COLS

    home = df[df["IS_HOME"] == 1][["GAME_ID", "GAME_DATE", "SEASON_ID"] + team_cols
                                  + ["PTS", "WIN", "PLUS_MINUS"]]
    away = df[df["IS_HOME"] == 0][["GAME_ID"] + team_cols + ["PTS"]]

    home = home.rename(columns={c: f"HOME_{c}" for c in home.columns
                                if c not in ("GAME_ID", "GAME_DATE", "SEASON_ID")})
    away = away.rename(columns={c: f"AWAY_{c}" for c in away.columns if c != "GAME_ID"})

    games = home.merge(away, on="GAME_ID", how="inner")

    # Targets
    games = games.rename(columns={"HOME_WIN": "HOME_WIN_TARGET",
                                  "HOME_PLUS_MINUS": "HOME_MARGIN"})

    # Model inputs: home minus away
    for f in FEATURE_COLS:
        games[f"DIFF_{f}"] = games[f"HOME_{f}"] - games[f"AWAY_{f}"]

    return games.sort_values("GAME_DATE").reset_index(drop=True)


def drop_early_season(games):
    keep = (games["HOME_GAMES_PLAYED"] >= MIN_GAMES) & (games["AWAY_GAMES_PLAYED"] >= MIN_GAMES)
    print(f"Dropping {(~keep).sum()} early-season games, keeping {keep.sum()}")
    return games[keep].reset_index(drop=True)


# ---------- 4. Leakage check ----------
def check_leakage(df, n_checks=5, seed=0):
    """Recompute features by hand for random games using only earlier games."""
    rng = np.random.default_rng(seed)
    candidates = df[df["GAMES_PLAYED"] >= MIN_GAMES]
    ok = True
    for idx in rng.choice(candidates.index, size=n_checks, replace=False):
        row = df.loc[idx]
        prior = df[(df["TEAM_ID"] == row["TEAM_ID"])
                   & (df["SEASON_ID"] == row["SEASON_ID"])
                   & (df["GAME_DATE"] < row["GAME_DATE"])].sort_values("GAME_DATE")
        manual_ppg = prior["PTS"].mean()
        manual_l10_win = prior["WIN"].tail(WINDOW).mean()
        good = (np.isclose(manual_ppg, row["SZN_PPG"])
                and np.isclose(manual_l10_win, row[f"L{WINDOW}_WIN_PCT"]))
        ok &= good
        print(f"{row['TEAM_ABBREVIATION']} {row['GAME_DATE'].date()}: "
              f"SZN_PPG {row['SZN_PPG']:.2f} vs manual {manual_ppg:.2f} | "
              f"L{WINDOW}_WIN {row[f'L{WINDOW}_WIN_PCT']:.2f} vs manual {manual_l10_win:.2f} "
              f"-> {'OK' if good else 'MISMATCH'}")
    print("Leakage check:", "PASSED" if ok else "FAILED")
    return ok


# ---------- Run ----------
def build_features():
    raw = load_raw()
    log = clean_game_log(raw)
    log = add_team_features(log)
    check_leakage(log)
    games = drop_early_season(pivot_to_games(log))
    out = PROC_DIR / "games_features.csv"
    games.to_csv(out, index=False)
    print(f"Saved {len(games)} games -> {out}")
    return log, games


if __name__ == "__main__":
    log, games = build_features()
    print(games.filter(regex="DIFF_|TARGET|MARGIN").describe().T)
    print("Home win rate:", games["HOME_WIN_TARGET"].mean().round(3))