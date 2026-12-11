'''
Ryan McLister
Junior Design Final Project
GUI front end for selector.py: pick an upcoming NBA game, see the model's prediction.

Usage (run from the project root, same place you run selector.py):
    python gui.py                       # live schedule, next 3 days
    python gui.py --days 5
    python gui.py --no-refresh          # cached schedule only
    python gui.py --today 2026-12-05    # pretend today is this date

Team logos are downloaded once and cached in data/logos/<ABBR>.png.
If a download fails (or you're offline) the GUI shows a text badge instead.
You can also drop your own PNGs into data/logos/ (e.g. BOS.png).
Optional: `pip install pillow` for smoother logo resizing.
'''

import argparse
import threading
import tkinter as tk
import urllib.request
from datetime import date
from pathlib import Path
from tkinter import ttk

import pandas as pd

from Features import MIN_GAMES
from Selector import GamePredictor, fetch_schedule, parse_schedule, upcoming_window

try:
    from PIL import Image, ImageTk
    HAVE_PIL = True
except ImportError:
    HAVE_PIL = False

LOGO_DIR = Path("data/logos")
LOGO_SIZE = 130
LOGO_URL = "https://a.espncdn.com/i/teamlogos/nba/500/{code}.png"
# NBA tricodes that differ from ESPN's logo filenames
ESPN_CODES = {"GSW": "gs", "NOP": "no", "NYK": "ny", "SAS": "sa", "UTA": "utah", "WAS": "wsh"}

BG = "#f4f5f7"
FONT = "Helvetica"


# ====================== Logos ======================
def get_logo(abbr, size=LOGO_SIZE):
    """Return a Tk PhotoImage for the team, or None if unavailable."""
    path = LOGO_DIR / f"{abbr}.png"
    if not path.exists():
        try:
            LOGO_DIR.mkdir(parents=True, exist_ok=True)
            code = ESPN_CODES.get(abbr, abbr.lower())
            req = urllib.request.Request(LOGO_URL.format(code=code),
                                         headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6) as resp:
                path.write_bytes(resp.read())
        except Exception:
            return None
    try:
        if HAVE_PIL:
            img = Image.open(path).convert("RGBA")
            img.thumbnail((size, size), Image.LANCZOS)
            return ImageTk.PhotoImage(img)
        img = tk.PhotoImage(file=str(path))
        factor = max(1, max(img.width(), img.height()) // size)
        return img.subsample(factor, factor)
    except Exception:
        return None


# ====================== App ======================
class App(tk.Tk):
    def __init__(self, today, days, refresh):
        super().__init__()
        self.title("NBA Game Predictor")
        self.geometry("580x700")
        self.minsize(520, 620)
        self.configure(bg=BG)

        self.today, self.days, self.refresh = today, days, refresh
        self.predictor = None
        self.window = None          # upcoming games DataFrame
        self._boot = {}             # filled by the background thread
        self._logo_ref = None       # keep a reference so Tk doesn't garbage-collect the image

        style = ttk.Style(self)
        style.configure("TFrame", background=BG)
        style.configure("TLabel", background=BG, font=(FONT, 11))
        style.configure("TLabelframe", background=BG)
        style.configure("TLabelframe.Label", background=BG, font=(FONT, 11, "bold"))
        style.configure("Treeview", rowheight=28, font=(FONT, 11))
        style.configure("Treeview.Heading", font=(FONT, 11, "bold"))
        style.configure("TButton", font=(FONT, 11), padding=6)

        self.container = ttk.Frame(self, padding=16)
        self.container.pack(fill="both", expand=True)

        self.show_loading()
        threading.Thread(target=self._startup, daemon=True).start()
        self.after(150, self._poll_startup)

    # ---------- helpers ----------
    def clear(self):
        for w in self.container.winfo_children():
            w.destroy()

    # ---------- startup ----------
    def _startup(self):
        """Runs off the main thread: train models + fetch schedule (both can be slow)."""
        try:
            self._boot["predictor"] = GamePredictor()
            data = fetch_schedule(self.today, refresh=self.refresh)
            self._boot["schedule"] = parse_schedule(data) if data else None
        except Exception as e:
            self._boot["error"] = str(e)
        self._boot["done"] = True

    def _poll_startup(self):
        if not self._boot.get("done"):
            self.after(150, self._poll_startup)
            return
        if "error" in self._boot:
            self.show_error(self._boot["error"])
            return
        self.predictor = self._boot["predictor"]
        sched = self._boot["schedule"]
        self.window = upcoming_window(sched, self.today, self.days) if sched is not None else None
        self.show_list()

    # ---------- screens ----------
    def show_loading(self):
        self.clear()
        ttk.Label(self.container, text="Loading models and schedule...",
                  font=(FONT, 14)).pack(pady=(220, 12))
        bar = ttk.Progressbar(self.container, mode="indeterminate", length=260)
        bar.pack()
        bar.start(12)

    def show_error(self, msg):
        self.clear()
        ttk.Label(self.container, text="Something went wrong", font=(FONT, 16, "bold")).pack(pady=(160, 8))
        ttk.Label(self.container, text=msg, wraplength=480, justify="center").pack(pady=8)
        ttk.Button(self.container, text="Quit", command=self.destroy).pack(pady=12)

    def show_list(self):
        self.clear()
        ttk.Label(self.container, text="NBA Game Predictor",
                  font=(FONT, 20, "bold")).pack(pady=(4, 2))
        ttk.Label(self.container,
                  text=f"Upcoming games: next {self.days} days from {self.today}",
                  foreground="#555").pack(pady=(0, 6))

        gap = (pd.Timestamp(self.today) - self.predictor.data_through).days
        if gap > 2:
            ttk.Label(self.container, foreground="#b45309", wraplength=520, justify="center",
                      text=f"Warning: game data ends {self.predictor.data_through.date()} "
                           f"({gap} days ago). Re-run your data pull and features so team stats are current."
                      ).pack(pady=(0, 6))

        if self.window is None or self.window.empty:
            msg = ("No schedule available." if self.window is None
                   else "No games found in this window.")
            ttk.Label(self.container, text=msg, font=(FONT, 12)).pack(pady=40)
            ttk.Button(self.container, text="Quit", command=self.destroy).pack()
            return

        frame = ttk.Frame(self.container)
        frame.pack(fill="both", expand=True, pady=6)
        cols = ("date", "time", "matchup")
        self.tree = ttk.Treeview(frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("date", text="Date")
        self.tree.heading("time", text="Time (ET)")
        self.tree.heading("matchup", text="Matchup")
        self.tree.column("date", width=110, anchor="center")
        self.tree.column("time", width=90, anchor="center")
        self.tree.column("matchup", width=240, anchor="center")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        for i, g in self.window.iterrows():
            self.tree.insert("", "end", iid=str(i),
                             values=(g["date"], g["time_et"], f"{g['away_abbr']}  @  {g['home_abbr']}"))
        self.tree.bind("<Double-1>", lambda e: self.on_predict())
        self.tree.bind("<Return>", lambda e: self.on_predict())

        btns = ttk.Frame(self.container)
        btns.pack(pady=10)
        ttk.Button(btns, text="Predict selected game", command=self.on_predict).pack(side="left", padx=6)
        ttk.Button(btns, text="Quit", command=self.destroy).pack(side="left", padx=6)
        ttk.Label(self.container, text="Tip: double-click a game to predict it.",
                  foreground="#777", font=(FONT, 9)).pack()

    def on_predict(self):
        sel = self.tree.selection()
        if not sel:
            return
        g = self.window.iloc[int(sel[0])]
        try:
            res = self.predictor.predict(g["home_id"], g["away_id"], g["date"])
        except Exception as e:
            self.show_error(f"Could not build a prediction: {e}")
            return
        self.show_result(res)

    def show_result(self, res):
        self.clear()
        home, away = res["home"], res["away"]

        ttk.Label(self.container, text=f"{away}  @  {home}",
                  font=(FONT, 18, "bold")).pack()
        ttk.Label(self.container, text=res["date"], foreground="#555").pack(pady=(0, 8))

        # --- Winner + logo ---
        top = ttk.Frame(self.container)
        top.pack(pady=4)
        logo = get_logo(res["winner"])
        if logo is not None:
            self._logo_ref = logo
            tk.Label(top, image=logo, bg=BG).pack(side="left", padx=(0, 16))
        else:
            tk.Label(top, text=res["winner"], font=(FONT, 28, "bold"), fg="white", bg="#1d428a",
                     width=5, height=2).pack(side="left", padx=(0, 16))

        p = res["win_prob"]
        info = ttk.Frame(top)
        info.pack(side="left")
        ttk.Label(info, text="Predicted winner", foreground="#555").pack(anchor="w")
        ttk.Label(info, text=res["winner"], font=(FONT, 26, "bold")).pack(anchor="w")
        tag = "  (toss-up)" if p < 0.55 else ""
        ttk.Label(info, text=f"{p:.0%} win probability{tag}", font=(FONT, 12)).pack(anchor="w")
        ttk.Progressbar(info, maximum=1.0, value=p, length=190).pack(anchor="w", pady=(4, 0))

        # --- Score ---
        box = ttk.LabelFrame(self.container, text="Predicted score", padding=8)
        box.pack(fill="x", pady=(10, 4))
        ttk.Label(box, text=f"{home} {res['home_pts']}   -   {away} {res['away_pts']}",
                  font=(FONT, 15, "bold")).pack()
        if res["margin_adjusted"]:
            ttk.Label(box, text="Margin model leaned the other way: very close game",
                      foreground="#777", font=(FONT, 9)).pack()

        # --- Second opinion ---
        box = ttk.LabelFrame(self.container, text="Second opinion", padding=8)
        box.pack(fill="x", pady=4)
        ttk.Label(box, text=f"{home} win chance:   Logistic Regression {res['p_home_logreg']:.0%}"
                            f"   |   Random Forest {res['p_home_forest']:.0%}").pack()
        agree = res["models_agree"]
        ttk.Label(box, text=f"Models {'agree' if agree else 'DISAGREE'}",
                  foreground="#15803d" if agree else "#b91c1c",
                  font=(FONT, 11, "bold")).pack()

        # --- Factors ---
        box = ttk.LabelFrame(self.container, text="Biggest factors", padding=8)
        box.pack(fill="x", pady=4)
        for r in res["reasons"]:
            ttk.Label(box, text=f"•  {r['feature']}: favors {r['favors']} "
                                f"(home minus away = {r['home_minus_away']:+.2f})").pack(anchor="w")

        # --- Notes ---
        short = [t for t, g in ((home, res["home_games_played"]), (away, res["away_games_played"]))
                 if g < MIN_GAMES]
        if short:
            ttk.Label(self.container, foreground="#b45309", wraplength=520, justify="center",
                      text=f"Caution: {', '.join(short)} has played fewer than {MIN_GAMES} games; "
                           f"early-season stats are noisy.").pack(pady=(6, 0))
        ttk.Label(self.container, foreground="#777", font=(FONT, 9), wraplength=520, justify="center",
                  text="Win probability is validated (about 66% accuracy in testing); "
                       "the score is a rough estimate.").pack(pady=(6, 0))

        # --- Navigation ---
        btns = ttk.Frame(self.container)
        btns.pack(pady=12)
        ttk.Button(btns, text="← Back to games", command=self.show_list).pack(side="left", padx=6)
        ttk.Button(btns, text="Quit", command=self.destroy).pack(side="left", padx=6)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=3, help="how many days ahead to list")
    ap.add_argument("--no-refresh", action="store_true", help="skip the live schedule fetch")
    ap.add_argument("--today", default=None, help="override today's date (YYYY-MM-DD)")
    args = ap.parse_args()

    today = args.today or date.today().strftime("%Y-%m-%d")
    App(today, args.days, refresh=not args.no_refresh).mainloop()


if __name__ == "__main__":
    main()