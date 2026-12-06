'''
Ryan McLister
Junior Design Final Project
Applying Machine Learning to NBA game predicting
Data sourcing module: pulls from nba_api and caches raw CSVs locally
'''

import time
from pathlib import Path

import pandas as pd
from nba_api.stats.static import teams
from nba_api.stats.endpoints import LeagueGameLog

# ---------- Config ----------
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# Completed seasons are pulled once and cached forever.
# The current season changes daily, so it gets refreshed on demand.
COMPLETED_SEASONS = ["2023-24", "2024-25", "2025-26"]
CURRENT_SEASON = "2026-27"

SLEEP_SECONDS = 2     # polite pause between API calls
MAX_RETRIES = 3
TIMEOUT = 60          # nba_api can be slow; default timeout is short


# ---------- Teams ----------
def get_all_teams():
    try:
        return teams.get_teams()
    except Exception as e:
        print(f"Error fetching teams: {e}")
        return []


def save_teams():
    path = RAW_DIR / "teams.csv"
    df = pd.DataFrame(get_all_teams())
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} teams -> {path}")
    return df


# ---------- Game logs ----------
def fetch_season_game_log(season, season_type="Regular Season"):
    """One row per team per game for the whole league (so 2 rows per game)."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            log = LeagueGameLog(
                season=season,
                season_type_all_star=season_type,
                player_or_team_abbreviation="T",   # 'T' = team logs, 'P' = player logs
                timeout=TIMEOUT,
            )
            return log.get_data_frames()[0]
        except Exception as e:
            print(f"  Attempt {attempt}/{MAX_RETRIES} failed for {season}: {e}")
            time.sleep(SLEEP_SECONDS * attempt)
    raise RuntimeError(f"Could not fetch {season} after {MAX_RETRIES} attempts")


def get_season_game_log(season, season_type="Regular Season", refresh=False):
    """Load from disk if cached, otherwise pull from the API and save."""
    tag = season_type.lower().replace(" ", "_")
    path = RAW_DIR / f"game_log_{season}_{tag}.csv"

    if path.exists() and not refresh:
        print(f"Loading cached {season} from {path}")
        return pd.read_csv(path)

    print(f"Fetching {season} {season_type} from API...")
    df = fetch_season_game_log(season, season_type)
    df.to_csv(path, index=False)
    print(f"  Saved {len(df)} rows -> {path}")
    time.sleep(SLEEP_SECONDS)
    return df


def load_all_game_logs(refresh_current=False):
    frames = [get_season_game_log(s) for s in COMPLETED_SEASONS]
    frames.append(get_season_game_log(CURRENT_SEASON, refresh=refresh_current))
    return pd.concat(frames, ignore_index=True)


# ---------- Run ----------
if __name__ == "__main__":
    team_df = save_teams()
    games = load_all_game_logs(refresh_current=True)  # re-pull current season each run

    print(f"\nTotal rows: {len(games)}")
    print(games.columns.tolist())
    print(games.head())

    print(games.groupby("SEASON_ID").size())
    print(games["GAME_ID"].value_counts().value_counts())  # expect mostly 2s