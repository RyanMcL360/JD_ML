'''
Ryan McLister
Junior Design Final Project
Game selector: pick an upcoming NBA game, see the model's prediction.

Key idea: upcoming-game features come from the SAME code path as training
(features.add_team_features). We append a placeholder row for each team's next
game and let the pipeline compute its "before this game" stats, so the model
never sees features built differently from how it was trained.

Usage:
    python selector.py                  # live schedule, next 7 days
    python selector.py --days 3
    python selector.py --no-refresh     # use cached schedule only
    python selector.py --today 2026-12-05   # pretend today is this date
'''

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from Features import MIN_GAMES, add_team_features, clean_game_log, load_raw, pivot_to_games
from Training.Train import MARGIN_TARGET, WIN_TARGET

PROC_FILE = Path("data/processed/games_features.csv")
TEAMS_FILE = Path("data/raw/teams.csv")
SCHEDULE_FILE = Path("data/raw/schedule.json")
SCHEDULE_URL = "https://cdn.nba.com/static/json/staticData/scheduleLeagueV2_1.json"

PLACEHOLDER_ID = -1     # numeric so it sorts alongside real GAME_IDs

FEATURE_LABELS = {
    "DIFF_SZN_WIN_PCT": "Season win %",
    "DIFF_SZN_PPG": "Season scoring",
    "DIFF_SZN_PAPG": "Season points allowed",
    "DIFF_L10_WIN_PCT": "Last-10 win %",
    "DIFF_L10_PPG": "Last-10 scoring",
    "DIFF_L10_PAPG": "Last-10 points allowed",
    "DIFF_REST_DAYS": "Rest days",
    "DIFF_BACK_TO_BACK": "Back-to-back",
}


# ====================== Schedule ======================
def _current_season_string(today):
    """'2026-12-05' -> '2026-27' (seasons start in October)."""
    t = pd.Timestamp(today)
    start = t.year if t.month >= 10 else t.year - 1
    return f"{start}-{(start + 1) % 100:02d}"


def _looks_like_schedule(data):
    return isinstance(data, dict) and "gameDates" in data.get("leagueSchedule", {})


def _fetch_via_nba_api(today):
    """Source 1: nba_api's own ScheduleLeagueV2 endpoint (uses headers the NBA accepts)."""
    from nba_api.stats.endpoints import ScheduleLeagueV2
    return ScheduleLeagueV2(season=_current_season_string(today), timeout=60).get_dict()


def _fetch_via_cdn(today):
    """Source 2: the public CDN file, with browser-like headers."""
    import requests
    r = requests.get(SCHEDULE_URL, timeout=30, headers={
        "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"),
        "Accept": "application/json, text/plain, */*",
        "Accept-Language": "en-US,en;q=0.9",
        "Origin": "https://www.nba.com",
        "Referer": "https://www.nba.com/",
    })
    r.raise_for_status()
    return r.json()


def fetch_schedule(today, refresh=True):
    """Try live sources in order, then fall back to the cached file.

    Last-resort manual option that always works: open SCHEDULE_URL in your browser,
    save the page as data/raw/schedule.json, and run with --no-refresh.
    """
    if refresh:
        for name, fetch in (("nba_api ScheduleLeagueV2", _fetch_via_nba_api),
                            ("NBA CDN file", _fetch_via_cdn)):
            try:
                data = fetch(today)
                if not _looks_like_schedule(data):
                    raise ValueError("response did not contain a schedule")
                SCHEDULE_FILE.parent.mkdir(parents=True, exist_ok=True)
                SCHEDULE_FILE.write_text(json.dumps(data))
                print(f"Schedule loaded from {name} -> {SCHEDULE_FILE}")
                return data
            except Exception as e:
                print(f"  {name} failed: {str(e)[:120]}")
    if SCHEDULE_FILE.exists():
        try:
            data = json.loads(SCHEDULE_FILE.read_text())
            if _looks_like_schedule(data):
                print(f"Using cached schedule: {SCHEDULE_FILE}")
                return data
            print(f"{SCHEDULE_FILE} exists but isn't a valid schedule file.")
        except Exception as e:
            print(f"Could not read {SCHEDULE_FILE}: {e}")
    return None


def parse_schedule(data):
    """Flatten the schedule JSON into one row per not-yet-played regular season game."""
    rows = []
    for day in data["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            if not str(g["gameId"]).startswith("002"):      # regular season only
                continue
            if g.get("gameStatus") != 1:                    # 1 = scheduled, not started
                continue
            rows.append({
                "game_id": g["gameId"],
                "date": g["gameDateEst"][:10],
                "time_et": g.get("gameDateTimeEst", "")[11:16],
                "home_id": g["homeTeam"]["teamId"],
                "home_abbr": g["homeTeam"]["teamTricode"],
                "away_id": g["awayTeam"]["teamId"],
                "away_abbr": g["awayTeam"]["teamTricode"],
            })
    cols = ["game_id", "date", "time_et", "home_id", "home_abbr", "away_id", "away_abbr"]
    return pd.DataFrame(rows, columns=cols).sort_values(["date", "time_et"]).reset_index(drop=True)


def upcoming_window(schedule_df, today, days):
    start = pd.Timestamp(today).strftime("%Y-%m-%d")
    end = (pd.Timestamp(today) + pd.Timedelta(days=days)).strftime("%Y-%m-%d")
    mask = (schedule_df["date"] >= start) & (schedule_df["date"] <= end)
    return schedule_df[mask].reset_index(drop=True)


# ====================== Predictor ======================
class GamePredictor:
    def __init__(self):
        teams = pd.read_csv(TEAMS_FILE)
        self.abbr = dict(zip(teams["id"], teams["abbreviation"]))
        self.id_by_abbr = {v: k for k, v in self.abbr.items()}
        self.full_name = dict(zip(teams["id"], teams["full_name"]))

        # Played games, cleaned the same way as in training
        self.log = clean_game_log(load_raw())
        self.data_through = self.log["GAME_DATE"].max()
        self.current_season = int(self.log["SEASON_ID"].max())
        self._train()

    def _train(self):
        df = pd.read_csv(PROC_FILE)
        self.feature_cols = [c for c in df.columns if c.startswith("DIFF_")]
        X = df[self.feature_cols]
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.logreg = LogisticRegression(max_iter=1000).fit(Xs, df[WIN_TARGET])
        self.forest = RandomForestClassifier(n_estimators=300, max_depth=5, min_samples_leaf=20,
                                             random_state=42, n_jobs=-1).fit(Xs, df[WIN_TARGET])
        self.margin_model = LinearRegression().fit(Xs, df[MARGIN_TARGET])
        print(f"Models trained on {len(df)} games. "
              f"Latest game in data: {self.data_through.date()}")

    def matchup_features(self, home_id, away_id, game_date):
        """One-row DataFrame of pre-game features for a hypothetical home vs away game."""
        two = self.log[self.log["TEAM_ID"].isin([home_id, away_id])]
        placeholders = pd.DataFrame([
            {"GAME_ID": PLACEHOLDER_ID, "GAME_DATE": pd.Timestamp(game_date),
             "TEAM_ID": home_id, "TEAM_ABBREVIATION": self.abbr[home_id],
             "SEASON_ID": self.current_season, "IS_HOME": 1},
            {"GAME_ID": PLACEHOLDER_ID, "GAME_DATE": pd.Timestamp(game_date),
             "TEAM_ID": away_id, "TEAM_ABBREVIATION": self.abbr[away_id],
             "SEASON_ID": self.current_season, "IS_HOME": 0},
        ])
        combined = pd.concat([two, placeholders], ignore_index=True)
        combined = combined.sort_values(["TEAM_ID", "GAME_DATE", "GAME_ID"]).reset_index(drop=True)
        combined = add_team_features(combined)      # same pipeline as training
        games = pivot_to_games(combined)
        row = games[games["GAME_ID"] == PLACEHOLDER_ID]
        if row.empty:
            raise ValueError("Could not build features for this matchup.")
        return row.iloc[[0]]

    def predict(self, home_id, away_id, game_date):
        row = self.matchup_features(home_id, away_id, game_date)
        Xs = self.scaler.transform(row[self.feature_cols])

        p_log = float(self.logreg.predict_proba(Xs)[0, 1])
        p_rf = float(self.forest.predict_proba(Xs)[0, 1])
        margin = float(self.margin_model.predict(Xs)[0])

        home, away = self.abbr[home_id], self.abbr[away_id]
        home_wins = p_log >= 0.5
        winner = home if home_wins else away
        win_prob = p_log if home_wins else 1 - p_log

        # Keep the displayed score consistent with the headline winner
        margin_adjusted = (margin > 0) != home_wins
        if margin_adjusted:
            margin = 1.0 if home_wins else -1.0

        # Score heuristic (NOT separately validated): expected points for each side from
        # season scoring/defense, then split by the predicted margin.
        r = row.iloc[0]
        total = ((r["HOME_SZN_PPG"] + r["AWAY_SZN_PAPG"]) / 2
                 + (r["AWAY_SZN_PPG"] + r["HOME_SZN_PAPG"]) / 2)
        home_pts = int(round((total + margin) / 2))
        away_pts = int(round((total - margin) / 2))
        if home_pts == away_pts:                     # no ties in basketball
            if home_wins:
                home_pts += 1
            else:
                away_pts += 1

        # Why: which features pushed the logistic model most (coef * scaled value)
        contrib = self.logreg.coef_[0] * Xs[0]
        order = np.argsort(-np.abs(contrib))[:3]
        reasons = []
        for i in order:
            col = self.feature_cols[i]
            favors = home if contrib[i] > 0 else away
            reasons.append({
                "feature": FEATURE_LABELS.get(col, col),
                "favors": favors,
                "home_minus_away": float(row.iloc[0][col]),
            })

        return {
            "date": pd.Timestamp(game_date).strftime("%Y-%m-%d"),
            "home": home, "away": away,
            "winner": winner, "win_prob": win_prob,
            "p_home_logreg": p_log, "p_home_forest": p_rf,
            "models_agree": (p_log >= 0.5) == (p_rf >= 0.5),
            "margin": margin, "margin_adjusted": margin_adjusted,
            "home_pts": home_pts, "away_pts": away_pts,
            "home_games_played": int(r["HOME_GAMES_PLAYED"]),
            "away_games_played": int(r["AWAY_GAMES_PLAYED"]),
            "reasons": reasons,
        }


# ====================== Display ======================
def print_prediction(res):
    home, away = res["home"], res["away"]
    line = "=" * 52
    print(f"\n{line}")
    print(f"  {away} @ {home}    {res['date']}")
    print(line)

    p = res["win_prob"]
    tag = "  (toss-up)" if p < 0.55 else ""
    print(f"Predicted winner : {res['winner']}  ({p:.0%} win probability){tag}")
    print(f"Predicted score  : {home} {res['home_pts']} - {away} {res['away_pts']}")
    if res["margin_adjusted"]:
        print("                   (margin model leaned the other way: very close game)")
    print(f"Second opinion   : {home} win chance  LogReg {res['p_home_logreg']:.0%}"
          f" | Forest {res['p_home_forest']:.0%}"
          f"  -> models {'agree' if res['models_agree'] else 'DISAGREE'}")

    print("Biggest factors  :")
    for r in res["reasons"]:
        print(f"   - {r['feature']}: favors {r['favors']} "
              f"(home minus away = {r['home_minus_away']:+.2f})")

    short = [t for t, g in ((home, res["home_games_played"]), (away, res["away_games_played"]))
             if g < MIN_GAMES]
    if short:
        print(f"Caution: {', '.join(short)} has played fewer than {MIN_GAMES} games; "
              f"early-season stats are noisy.")
    print("Note: win probability is validated (about 66% accuracy in testing); "
          "the score is a rough estimate.")


# ====================== CLI ======================
def pick_manual(predictor, today):
    names = ", ".join(sorted(predictor.id_by_abbr))
    print(f"Teams: {names}")
    home = input("Home team abbreviation: ").strip().upper()
    away = input("Away team abbreviation: ").strip().upper()
    if home not in predictor.id_by_abbr or away not in predictor.id_by_abbr or home == away:
        print("Invalid matchup.")
        return None
    return predictor.id_by_abbr[home], predictor.id_by_abbr[away], today


def run_cli(predictor, schedule_df, today, days):
    window = upcoming_window(schedule_df, today, days) if schedule_df is not None else None

    gap = (pd.Timestamp(today) - predictor.data_through).days
    if gap > 2:
        print(f"\nWarning: your game data ends {predictor.data_through.date()} ({gap} days ago). "
              f"Re-run your data pull and features.py so team stats are current.")

    while True:
        print(f"\n--- Upcoming games (next {days} days from {today}) ---")
        if window is None or window.empty:
            print("(no schedule games found)")
        else:
            for i, g in window.iterrows():
                print(f"{i + 1:>3}. {g['date']} {g['time_et']} ET   "
                      f"{g['away_abbr']} @ {g['home_abbr']}")
        choice = input("\nEnter a game number, 'm' for a manual matchup, or 'q' to quit: ").strip().lower()

        if choice == "q":
            break
        if choice == "m":
            picked = pick_manual(predictor, today)
        elif choice.isdigit() and window is not None and 1 <= int(choice) <= len(window):
            g = window.iloc[int(choice) - 1]
            picked = (g["home_id"], g["away_id"], g["date"])
        else:
            print("Not a valid choice.")
            continue

        if picked:
            print_prediction(predictor.predict(*picked))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=7, help="how many days ahead to list")
    ap.add_argument("--no-refresh", action="store_true", help="skip the live schedule fetch")
    ap.add_argument("--today", default=None, help="override today's date (YYYY-MM-DD)")
    args = ap.parse_args()

    today = args.today or date.today().strftime("%Y-%m-%d")
    predictor = GamePredictor()

    data = fetch_schedule(today, refresh=not args.no_refresh)
    schedule_df = parse_schedule(data) if data else None
    if schedule_df is None:
        print("No schedule available; manual matchup mode only.")
    run_cli(predictor, schedule_df, today, args.days)


if __name__ == "__main__":
    main()